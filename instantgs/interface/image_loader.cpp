#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <immintrin.h>
#include <jpeglib.h>
#include <libdeflate.h>

namespace py = pybind11;

namespace {

using ByteArray = py::array_t<uint8_t, py::array::c_style>;

constexpr int kChannels = 3;
constexpr int kBlockRows = 8;
constexpr int kBlockColumns = 64;
constexpr int kVectorBytes = 32;
constexpr int kWeightBits = 22;
constexpr int kLowWeightBits = 15;

constexpr uint8_t kRgb = 2, kRgba = 6;
constexpr uint8_t kLeft = 1, kUp = 2, kAverage = 3, kPaeth = 4;

struct Planes {
  uint8_t* data;
  int width, height;
};

// Two neighbouring weights, each split into high << kLowWeightBits | low. Low and high hold two 16-bit factors each.
struct WeightPair {
  uint32_t low, high;
};

// 16-bit values [channel][row][2 neighbouring pixels].
struct alignas(kVectorBytes) PixelPairs {
  __m256i channels[kChannels];
};

double bicubic(double x)
{
  constexpr double a = -0.5;
  x = std::abs(x);
  if (x < 1.0)
    return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
  return x < 2.0 ? (((x - 5.0) * x + 8.0) * x - 4.0) * a : 0.0;
}

// The weights and their rounding are those of Pillow. Output i sums counts[i] pairs of inputs from starts[i].
struct ResizeWeights {
  int max_pairs;
  std::vector<int> starts, ends, counts;
  std::vector<WeightPair> values;

  ResizeWeights(int input_size, int output_size, int block_size)
      : starts(output_size), ends(output_size), counts(output_size)
  {
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0), inverse = 1.0 / filter_scale, support = 2.0 * filter_scale;
    max_pairs = static_cast<int>(std::ceil(support)) + 1;
    values.resize(static_cast<size_t>(output_size) * max_pairs);
    std::vector<double> window(2 * max_pairs);
    for (int i = 0; i < output_size; ++i) {
      const double center = (i + 0.5) * scale;
      const int first = std::max(static_cast<int>(center - support + 0.5), 0);
      starts[i] = i % block_size == 0 ? first : first - (first - starts[i - 1]) % 2;
      ends[i] = std::min(static_cast<int>(center + support + 0.5), input_size);
      counts[i] = (ends[i] - starts[i] + 1) / 2;
      double sum = 0.0;
      for (int k = first; k < ends[i]; ++k)
        sum += window[k - first] = bicubic((k - center + 0.5) * inverse);
      for (int k = first; k < ends[i]; ++k) {
        const double weight = window[k - first] / sum * (1 << kWeightBits);
        const int rounded = static_cast<int>(weight + std::copysign(0.5, weight));
        const int offset = k - starts[i], shift = offset % 2 * 16;
        WeightPair& pair = values[static_cast<size_t>(i) * max_pairs + offset / 2];
        pair.low |= static_cast<uint32_t>(rounded & ((1 << kLowWeightBits) - 1)) << shift;
        pair.high |= static_cast<uint32_t>(rounded >> kLowWeightBits & 0xFFFF) << shift;
      }
    }
  }

  const WeightPair* operator[](int i) const { return &values[static_cast<size_t>(i) * max_pairs]; }
};

// Only these functions use AVX2, so that a CPU without it can load the module. Tree PRE would copy the sums of the
// inner loops at every step.
#pragma GCC push_options
#pragma GCC target("avx2")
#pragma GCC optimize("no-tree-pre")

struct WeightedSums {
  __m256i low, high;

  WeightedSums() : low(_mm256_set1_epi32(1 << (kWeightBits - 1))), high(_mm256_setzero_si256()) {}

  void add(__m256i pixels, const WeightPair& weights)
  {
    low = _mm256_add_epi32(low, _mm256_madd_epi16(pixels, _mm256_set1_epi32(weights.low)));
    high = _mm256_add_epi32(high, _mm256_madd_epi16(pixels, _mm256_set1_epi32(weights.high)));
  }

  __m256i rounded() const
  {
    return _mm256_srai_epi32(_mm256_add_epi32(low, _mm256_slli_epi32(high, kLowWeightBits)), kWeightBits);
  }
};

void pairPixels(const uint8_t* input, size_t stride, int width, PixelPairs* pairs)
{
  // Bytes [R0 G0 R1 G1], [B0 R2 B1 R3] and [G2 B2 G3 B3] of 4 pixels.
  const __m256i neighbours = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(0, 1, 3, 4, 2, 6, 5, 9, 7, 8, 10, 11, -1, -1, -1, -1));
  const __m256i low_bytes = _mm256_set1_epi16(0xFF);
  for (int x = 0; x < width; x += 4, input += 4 * kChannels, pairs += 2) {
    __m256i rows[4];
    for (int row = 0; row < 4; ++row)
      rows[row] = _mm256_shuffle_epi8(_mm256_set_m128i(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(input + (row + 4) * stride)),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(input + row * stride))), neighbours);
    const __m256i even = _mm256_unpacklo_epi32(rows[0], rows[2]), odd = _mm256_unpacklo_epi32(rows[1], rows[3]);
    const __m256i red_green = _mm256_unpacklo_epi32(even, odd), blue_red = _mm256_unpackhi_epi32(even, odd);
    const __m256i green_blue = _mm256_unpacklo_epi32(
        _mm256_unpackhi_epi32(rows[0], rows[2]), _mm256_unpackhi_epi32(rows[1], rows[3]));
    pairs[0] = {_mm256_and_si256(red_green, low_bytes), _mm256_srli_epi16(red_green, 8),
                _mm256_and_si256(blue_red, low_bytes)};
    pairs[1] = {_mm256_srli_epi16(blue_red, 8), _mm256_and_si256(green_blue, low_bytes),
                _mm256_srli_epi16(green_blue, 8)};
  }
}

// Writes the columns [begin, end) of 8 rows as [row][channel][plane_width].
void resizeRows(const PixelPairs* pairs, const ResizeWeights& weights, int begin, int end, int plane_width,
                uint8_t* output)
{
  const __m256i transpose = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
  for (int x = begin; x < end; x += 4) {
    __m256i pixels[kChannels][4];
    for (int i = 0; i < 4; ++i) {
      const int column = std::min(x + i, end - 1), count = weights.counts[column];
      const WeightPair* const column_weights = weights[column];
      const PixelPairs* const input = pairs + (weights.starts[column] - weights.starts[begin]) / 2;
      WeightedSums sums[kChannels];
      for (int k = 0; k < count; ++k)
        for (int channel = 0; channel < kChannels; ++channel)
          sums[channel].add(input[k].channels[channel], column_weights[k]);
      for (int channel = 0; channel < kChannels; ++channel)
        pixels[channel][i] = sums[channel].rounded();
    }
    for (int channel = 0; channel < kChannels; ++channel) {
      const __m256i* const columns = pixels[channel];
      const __m256i words = _mm256_packus_epi16(
          _mm256_packs_epi32(columns[0], columns[1]), _mm256_packs_epi32(columns[2], columns[3]));
      alignas(kVectorBytes) uint8_t block[kBlockRows][4];
      _mm256_store_si256(reinterpret_cast<__m256i*>(block), _mm256_shuffle_epi8(words, transpose));
      for (int row = 0; row < kBlockRows; ++row)
        std::memcpy(output + (static_cast<size_t>(row) * kChannels + channel) * plane_width + x, block[row], 4);
    }
  }
}

void sumRows(const uint8_t* const* rows, const WeightPair* weights, int count, int size, uint8_t* output)
{
  const __m256i zero = _mm256_setzero_si256();
  for (int x = 0; x < size; x += kVectorBytes) {
    WeightedSums sums[4];
    for (int k = 0; k < count; ++k) {
      const __m256i first = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[2 * k] + x));
      const __m256i second = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[2 * k + 1] + x));
      const __m256i left = _mm256_unpacklo_epi8(first, second), right = _mm256_unpackhi_epi8(first, second);
      sums[0].add(_mm256_unpacklo_epi8(left, zero), weights[k]);
      sums[1].add(_mm256_unpackhi_epi8(left, zero), weights[k]);
      sums[2].add(_mm256_unpacklo_epi8(right, zero), weights[k]);
      sums[3].add(_mm256_unpackhi_epi8(right, zero), weights[k]);
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + x), _mm256_packus_epi16(
        _mm256_packs_epi32(sums[0].rounded(), sums[1].rounded()),
        _mm256_packs_epi32(sums[2].rounded(), sums[3].rounded())));
  }
}

void splitRow(const uint8_t* input, size_t width, size_t plane_size, uint8_t* output)
{
  uint8_t *const red = output, *const green = red + plane_size, *const blue = green + plane_size;
  for (size_t x = 0; x < width; ++x) {
    red[x] = input[kChannels * x];
    green[x] = input[kChannels * x + 1];
    blue[x] = input[kChannels * x + 2];
  }
}

// Undoes the PNG filters of 8 rows at once, each row one pixel behind the row above. The last output row holds the row
// above on entry. Up to 7 pixels beside the rows are written.
void undoFilters(const uint8_t* input, size_t input_stride, int pixel_bytes, int width, uint8_t* output,
                 size_t output_stride)
{
  typedef uint32_t Pixels __attribute__((vector_size(kVectorBytes)));
  typedef uint8_t Bytes __attribute__((vector_size(kVectorBytes)));
  const auto load = [&](const uint8_t* bytes, size_t step) {
    Pixels pixels;
    for (int row = 0; row < kBlockRows; ++row) {
      uint32_t pixel;
      std::memcpy(&pixel, bytes + row * step, sizeof(pixel));
      pixels[row] = pixel;
    }
    return pixels;
  };
  const Pixels rows = {0, 1, 2, 3, 4, 5, 6, 7}, rows_above = {7, 0, 1, 2, 3, 4, 5, 6};
  const Bytes zero = {}, filter = reinterpret_cast<Bytes>((load(input, input_stride) & 0xFF) * 0x01010101);
  const uint8_t* const above = output + (kBlockRows - 1) * output_stride;
  Bytes left = zero, corner = zero;
  for (int step = 0; step < width + kBlockRows - 1; ++step) {
    const Pixels filtered = load(input + 1 + step * pixel_bytes, input_stride - pixel_bytes) & (rows <= step);
    Pixels pixels = __builtin_shuffle(reinterpret_cast<Pixels>(left), rows_above);
    std::memcpy(&pixels, above + step * kChannels, sizeof(int32_t));
    const Bytes up = reinterpret_cast<Bytes>(pixels);
    const Bytes average = (left & up) + ((left ^ up) >> 1);
    const Bytes low = left < up ? left : up, high = left < up ? up : left;
    const Bytes to_low = corner > low ? corner - low : zero, to_high = high > corner ? high - corner : zero;
    const Bytes low_or_corner = to_low >= to_high && to_low - to_high >= to_high ? low : corner;
    const Bytes paeth = to_high >= to_low && to_high - to_low >= to_low ? high : low_or_corner;
    Bytes predicted = filter == kLeft ? left : zero;
    predicted = filter == kUp ? up : predicted;
    predicted = filter == kAverage ? average : predicted;
    predicted = filter == kPaeth ? paeth : predicted;
    left = reinterpret_cast<Bytes>(filtered) + predicted;
    corner = up;
    pixels = reinterpret_cast<Pixels>(left);
    for (int row = 0; row < kBlockRows; ++row) {
      const uint32_t pixel = pixels[row];
      std::memcpy(output + row * output_stride + (step - row) * kChannels, &pixel, sizeof(pixel));
    }
  }
}

#pragma GCC pop_options

int roundUp(int value, int multiple)
{
  return (value + multiple - 1) / multiple * multiple;
}

template <typename ReadRow>
void resizeImage(const ReadRow& read_row, int input_width, int input_height, const Planes& output)
{
  const auto [data, width, height] = output;
  const ResizeWeights horizontal(input_width, width, kBlockColumns), vertical(input_height, height, 1);
  const size_t input_stride = static_cast<size_t>(input_width) * kChannels + sizeof(__m128i);
  const int plane_width = roundUp(width, kVectorBytes), stride = kChannels * plane_width;
  const int ring_rows = roundUp(2 * vertical.max_pairs + kBlockRows, kBlockRows);
  std::vector<uint8_t> input(kBlockRows * input_stride), ring(static_cast<size_t>(ring_rows) * stride), row(stride);
  std::vector<PixelPairs> pairs(input_width / 2 + 4);
  std::vector<const uint8_t*> rows(2 * vertical.max_pairs);
  int next_row = 0;
  for (int y = 0; y < height; ++y) {
    for (; next_row < vertical.ends[y]; next_row += kBlockRows) {
      for (int i = 0; i < std::min(kBlockRows, input_height - next_row); ++i)
        read_row(&input[i * input_stride]);
      uint8_t* const resized = &ring[static_cast<size_t>(next_row % ring_rows) * stride];
      for (int x = 0; x < width; x += kBlockColumns) {
        const int end = std::min(x + kBlockColumns, width), first = horizontal.starts[x];
        pairPixels(&input[first * kChannels], input_stride, horizontal.ends[end - 1] - first, pairs.data());
        resizeRows(pairs.data(), horizontal, x, end, plane_width, resized);
      }
    }
    for (size_t k = 0; k < rows.size(); ++k)
      rows[k] = &ring[(vertical.starts[y] + k) % ring_rows * stride];
    sumRows(rows.data(), vertical[y], vertical.counts[y], stride, row.data());
    for (int channel = 0; channel < kChannels; ++channel)
      std::memcpy(data + (static_cast<size_t>(channel) * height + y) * width, &row[channel * plane_width], width);
  }
}

template <typename ReadRow>
void writeImage(const ReadRow& read_row, int input_width, int input_height, const Planes& output)
{
  const auto [data, width, height] = output;
  if (input_width != width || input_height != height)
    return resizeImage(read_row, input_width, input_height, output);
  std::vector<uint8_t> row(static_cast<size_t>(width) * kChannels);
  for (int y = 0; y < height; ++y) {
    read_row(row.data());
    splitRow(row.data(), width, static_cast<size_t>(width) * height, data + static_cast<size_t>(y) * width);
  }
}

void require(bool supported)
{
  if (!supported)
    throw std::runtime_error("unsupported image");
}

void decodeJpeg(std::string_view file, const Planes& output)
{
  jpeg_error_mgr errors;
  jpeg_decompress_struct info;
  info.err = jpeg_std_error(&errors);
  errors.error_exit = [](j_common_ptr) { throw std::runtime_error("unsupported image"); };
  errors.emit_message = [](j_common_ptr, int level) { require(level >= 0); };
  jpeg_create_decompress(&info);
  const std::unique_ptr<jpeg_decompress_struct, decltype(&jpeg_destroy_decompress)> owner(
      &info, &jpeg_destroy_decompress);
  jpeg_mem_src(&info, reinterpret_cast<const uint8_t*>(file.data()), file.size());
  jpeg_read_header(&info, TRUE);
  info.out_color_space = JCS_RGB;
  jpeg_start_decompress(&info);
  const auto read_row = [&](uint8_t* row) { jpeg_read_scanlines(&info, &row, 1); };
  writeImage(read_row, info.output_width, info.output_height, output);
  jpeg_finish_decompress(&info);
}

uint32_t bigEndian(std::string_view bytes)
{
  uint32_t value;
  std::memcpy(&value, bytes.data(), sizeof(value));
  return __builtin_bswap32(value);
}

struct PngChunk {
  std::string_view name, data;
};

PngChunk takeChunk(std::string_view& file)
{
  constexpr size_t kFrame = 12;
  require(file.size() >= kFrame);
  const size_t size = bigEndian(file);
  require(size <= file.size() - kFrame);
  const PngChunk chunk{file.substr(4, 4), file.substr(8, size)};
  file.remove_prefix(size + kFrame);
  return chunk;
}

// The first run of IDAT chunks is the image. Its checksum shows whether it is whole.
std::string takeImageData(std::string_view file)
{
  PngChunk chunk = takeChunk(file);
  while (chunk.name != "IDAT")
    chunk = takeChunk(file);
  std::string data;
  for (; chunk.name == "IDAT"; chunk = takeChunk(file))
    data += chunk.data;
  return data;
}

void decodePng(std::string_view file, const Planes& output)
{
  const std::string_view header = takeChunk(file).data;
  const int width = bigEndian(header), height = bigEndian(header.substr(4));
  const int depth = header[8], colour_type = header[9], interlace = header[12];
  require(depth == 8 && (colour_type == kRgb || colour_type == kRgba) && interlace == 0);
  const int pixel_bytes = colour_type == kRgba ? 4 : 3;
  const std::string data = takeImageData(file);
  const size_t filtered_stride = static_cast<size_t>(width) * pixel_bytes + 1;
  const std::unique_ptr<uint8_t[]> filtered(
      new uint8_t[filtered_stride * roundUp(height, kBlockRows) + sizeof(int32_t)]);
  const std::unique_ptr<libdeflate_decompressor, decltype(&libdeflate_free_decompressor)> decompressor(
      libdeflate_alloc_decompressor(), &libdeflate_free_decompressor);
  require(libdeflate_zlib_decompress(decompressor.get(), data.data(), data.size(), filtered.get(),
                                     filtered_stride * height, nullptr) == LIBDEFLATE_SUCCESS);

  constexpr size_t kPadding = kBlockRows * sizeof(int32_t);
  const size_t row_bytes = static_cast<size_t>(width) * kChannels, stride = row_bytes + kPadding;
  std::vector<uint8_t> block(kPadding + kBlockRows * stride);
  int y = 0;
  const auto read_row = [&](uint8_t* row) {
    const uint8_t* const next = &filtered[y * filtered_stride];
    require(*next <= kPaeth);
    if (y % kBlockRows == 0)
      undoFilters(next, filtered_stride, pixel_bytes, width, &block[kPadding], stride);
    std::memcpy(row, &block[kPadding + y % kBlockRows * stride], row_bytes);
    ++y;
  };
  writeImage(read_row, width, height, output);
}

// False if Pillow has to read the file. The output may then hold a part of the image.
bool decodeImage(const ByteArray& file, ByteArray output)
{
  constexpr std::string_view kPngStart("\x89PNG\r\n\x1a\n\0\0\0\rIHDR", 16);
  const std::string_view bytes(reinterpret_cast<const char*>(file.data()), file.size());
  const Planes planes{output.mutable_data(), static_cast<int>(output.shape(2)), static_cast<int>(output.shape(1))};
  const py::gil_scoped_release release;
  if (!__builtin_cpu_supports("avx2"))
    return false;
  try {
    if (bytes.substr(0, kPngStart.size()) == kPngStart)
      decodePng(bytes.substr(8), planes);
    else
      decodeJpeg(bytes, planes);
    return true;
  } catch (const std::runtime_error&) {
    return false;
  }
}

}

PYBIND11_MODULE(instantgs_image_loader, image_loader)
{
  image_loader.def("decode_image", &decodeImage, py::arg("file"), py::arg("output").noconvert());
}
