// Runs one kernel from a .metallib over a 1-D grid and prints its buffers.
//
// Usage:
//   run-grid <file.metallib> <kernel> <threadgroups> <threads-per-group> <arg>...
//
// Each <arg> binds the next [[buffer(i)]] slot, in order:
//   <type>:<count>:<init>   buffer of <count> elements of <type>: f32 (float),
//                           f16 (half), bf16 (bfloat) or i32 (int)
//   i32:<value>             32-bit integer scalar, passed by value (setBytes)
// So an i32 argument with one colon is a scalar, and with two a buffer.
//
// <init> sets the elements of a buffer:
//   iota                    0, 1, 2, ...
//   iota*<k>                0, k, 2k, ...
//   fill=<v>                every element set to v
//
// For f32, k and v are decimals rounded to float, such as nan, -0 or the
// exact 1.00000095367431640625, and element i of iota*<k> is float(i) * k
// rounded to float. For f16 and bf16, k and v are decimals such as nan, inf
// or -0, read as the nearest double, and every element must be exact in the
// type: no rounding, and no overflow to infinity. So iota goes up to 2048 in
// f16 and to 256 in bf16. For i32, k and v are decimal integers, and every
// element must fit in 32 bits. run-grid stops with an error at the first
// element that breaks these rules, such as fill=0.1 in f16, and names the
// nearest value of the type.
//
// After the run, every buffer is printed to stdout, one element per line,
// as "arg<i>[<j>] = <value>". An i32 prints as a signed decimal. A float
// prints the fewest digits that read back as the same value of its type,
// the nearest such decimal if there are several. It takes the fixed or the
// scientific form, whichever is shorter (fixed on a tie), and a whole number
// in the fixed form keeps all its digits, with ".0" added (3.0, -1.0). So
// the f16 1 + 2^-10 prints as 1.001 (as f32: 1.0009766), the bf16 1 + 2^-7
// as 1.01, and the f16 65504 as 65504.0. An f16 or bf16 NaN prints as nan or
// -nan, by its sign. Python prints the same for an f32 when the value needs
// no more digits as a float64 and its fixed form is the shorter: here
// 1 + 2^-9 is 1.0019531 (Python: 1.001953125) and 2000000 is 2e+06 (Python:
// 2000000.0). The GPU name goes to stderr, so stdout can be compared exactly
// with a reference.
//
// Built by test/CMakeLists.txt on macOS and used in tests as %run_grid.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

[[noreturn]] void fail(const std::string &message) {
  std::fprintf(stderr, "error: %s\n", message.c_str());
  std::exit(1);
}

bool parseInt(const std::string &text, long long &value) {
  auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
  return ec == std::errc() && end == text.data() + text.size();
}

bool parseFloat(const std::string &text, float &value) {
  auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
  return ec == std::errc() && end == text.data() + text.size();
}

bool parseDouble(const std::string &text, double &value) {
  auto [end, ec] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  return ec == std::errc() && end == text.data() + text.size();
}

// Gives `value` with the fewest digits that read back as the same double.
std::string formatDouble(double value) {
  char buffer[64];
  auto [end, ec] = std::to_chars(buffer, buffer + sizeof(buffer), value);
  return std::string(buffer, end);
}

std::vector<float> initialValues(long long count, const std::string &init) {
  std::vector<float> values(count);
  float k;
  if (init == "iota") {
    for (long long i = 0; i < count; ++i)
      values[i] = float(i);
  } else if (init.rfind("iota*", 0) == 0 && parseFloat(init.substr(5), k)) {
    for (long long i = 0; i < count; ++i)
      values[i] = float(i) * k;
  } else if (init.rfind("fill=", 0) == 0 && parseFloat(init.substr(5), k)) {
    values.assign(count, k);
  } else {
    fail("unknown f32 buffer initializer '" + init + "'");
  }
  return values;
}

// Adds ".0" to a number printed with no point and no exponent, so that a
// whole float reads as a float: 3 becomes 3.0. nan and inf stay as they are.
std::string withPoint(std::string text) {
  if (text.find_first_of(".eEna") == std::string::npos)
    text += ".0";
  return text;
}

std::string formatFloat(float value) {
  char buffer[64];
  auto [end, ec] = std::to_chars(buffer, buffer + sizeof(buffer), value);
  return withPoint(std::string(buffer, end));
}

// A 16-bit float type: a sign bit, `exponentBits` bits of biased exponent and
// `precision - 1` bits of fraction, as in IEEE half.
struct NarrowFloat {
  const char *name;
  int precision; // significant bits, with the implicit leading 1
  int exponentBits;

  int fractionBits() const { return precision - 1; }
  int bias() const { return (1 << (exponentBits - 1)) - 1; }
  int allOnes() const { return (1 << exponentBits) - 1; }
};

const NarrowFloat kHalf = {"f16", /* precision= */ 11, /* exponentBits= */ 5};
const NarrowFloat kBfloat = {"bf16", /* precision= */ 8, /* exponentBits= */ 8};

// Rounds `value` to the nearest value of `type`, ties to even: to a multiple
// of 2^(e - precision + 1) for 2^e <= |value| < 2^(e + 1). Below the smallest
// normal value, e stays at the smallest normal exponent, which gives the
// spacing of the denormals (2^-24 in f16). A result above the largest finite
// value becomes infinity. NaN, infinities and zeros stay as they are.
double roundToNarrow(double value, const NarrowFloat &type) {
  if (value == 0 || !std::isfinite(value))
    return value;
  int exponent; // |value| is in [2^(exponent - 1), 2^exponent)
  std::frexp(value, &exponent);
  int step = std::max(exponent - 1, 1 - type.bias()) - type.fractionBits();
  double rounded = std::ldexp(std::nearbyint(std::ldexp(value, -step)), step);
  double largest =
      std::ldexp(2 - std::ldexp(1, -type.fractionBits()), type.bias());
  return std::fabs(rounded) > largest ? std::copysign(INFINITY, value)
                                      : rounded;
}

// Gives the bits of `value` in `type`. `value` must be a value of the type, as
// roundToNarrow gives one. A NaN becomes the quiet NaN of its sign.
uint16_t encodeNarrow(double value, const NarrowFloat &type) {
  int sign = std::signbit(value) ? 0x8000 : 0;
  int infinity = type.allOnes() << type.fractionBits();
  if (std::isnan(value))
    return sign | infinity | (1 << (type.fractionBits() - 1));
  if (std::isinf(value))
    return sign | infinity;
  if (value == 0)
    return sign;
  int exponent;
  std::frexp(value, &exponent);
  int binade = std::max(exponent - 1, 1 - type.bias());
  // The significand's leading 1, absent in a denormal, adds 1 to the biased
  // exponent.
  int significand =
      int(std::ldexp(std::fabs(value), type.fractionBits() - binade));
  return sign |
         (((binade + type.bias() - 1) << type.fractionBits()) + significand);
}

// Gives the value of `bits` in `type`, exactly.
double decodeNarrow(uint16_t bits, const NarrowFloat &type) {
  int field = (bits >> type.fractionBits()) & type.allOnes();
  int fraction = bits & ((1 << type.fractionBits()) - 1);
  double magnitude;
  if (field == type.allOnes())
    magnitude = fraction ? NAN : INFINITY;
  else if (field == 0)
    magnitude = std::ldexp(fraction, 1 - type.bias() - type.fractionBits());
  else
    magnitude = std::ldexp(fraction + (1 << type.fractionBits()),
                           field - type.bias() - type.fractionBits());
  return bits & 0x8000 ? -magnitude : magnitude;
}

// Gives the bits of a buffer of `count` elements of `type`, as `init` sets
// them. Stops with an error at the first element that is not exact in
// `type`. Element i of iota*<k> is i * k in double, which is exact: element
// 1 is k, so k must be exact in `type`, with at most 11 significant bits.
std::vector<uint16_t> narrowInitialValues(long long count,
                                          const std::string &init,
                                          const NarrowFloat &type,
                                          const std::string &spec) {
  double k = 0;
  bool iota = init == "iota";
  bool scaled = init.rfind("iota*", 0) == 0 && parseDouble(init.substr(5), k);
  bool fill = init.rfind("fill=", 0) == 0 && parseDouble(init.substr(5), k);
  if (!iota && !scaled && !fill)
    fail(std::string("unknown ") + type.name + " buffer initializer '" + init +
         "'");
  std::vector<uint16_t> bits(count);
  for (long long i = 0; i < count; ++i) {
    double value = fill ? k : iota ? double(i) : double(i) * k;
    double nearest = roundToNarrow(value, type);
    if (nearest != value && !std::isnan(value))
      fail("element " + std::to_string(i) + " of '" + spec + "' is " +
           formatDouble(value) + ", which " + type.name +
           " cannot hold exactly (nearest: " + formatDouble(nearest) + ")");
    bits[i] = encodeNarrow(value, type);
  }
  return bits;
}

// Gives the elements of a buffer of `count` i32 elements, as `init` sets
// them. Stops with an error at the first element that does not fit in 32
// bits. The elements of iota*<k> grow in size from element 1, which is k, so
// i * k stops before it can overflow a long long.
std::vector<int32_t> integerInitialValues(long long count,
                                          const std::string &init,
                                          const std::string &spec) {
  long long k = 0;
  bool iota = init == "iota";
  bool scaled = init.rfind("iota*", 0) == 0 && parseInt(init.substr(5), k);
  bool fill = init.rfind("fill=", 0) == 0 && parseInt(init.substr(5), k);
  if (!iota && !scaled && !fill)
    fail("unknown i32 buffer initializer '" + init + "'");
  std::vector<int32_t> values(count);
  for (long long i = 0; i < count; ++i) {
    long long value = fill ? k : iota ? i : i * k;
    if (value < INT32_MIN || value > INT32_MAX)
      fail("element " + std::to_string(i) + " of '" + spec + "' is " +
           std::to_string(value) + ", which does not fit in i32");
    values[i] = int32_t(value);
  }
  return values;
}

// Prints `bits` of `type` as formatFloat prints a float, but with the fewest
// digits that read back as the same value of `type`. A NaN prints as nan or
// -nan. For each number of digits, it tries the nearest decimal, then the
// decimal on the other side of the value. The second try matters only next
// to a power of two: the gap below it is half the gap above, so a decimal
// above can read back when a nearer one below does not.
std::string formatNarrow(uint16_t bits, const NarrowFloat &type) {
  double value = decodeNarrow(bits, type);
  if (std::isnan(value))
    return std::signbit(value) ? "-nan" : "nan";
  if (value == 0 || std::isinf(value))
    return formatFloat(float(value));
  double magnitude = std::fabs(value);
  // Reads digits * 10^exponent into `decimal`, and checks that it rounds to
  // `magnitude` in `type`.
  auto readsBack = [&](long long digits, int exponent, double &decimal) {
    parseDouble(std::to_string(digits) + "e" + std::to_string(exponent),
                decimal);
    return roundToNarrow(decimal, type) == magnitude;
  };
  long long digits = 0;
  int exponent = 0; // the decimal is digits * 10^exponent
  for (int count = 1;; ++count) {
    if (count > 17)
      fail("no decimal reads back as " + formatDouble(value));
    // "%.*e" gives the nearest decimal with `count` digits as "d.ddde+xx".
    char text[32];
    std::snprintf(text, sizeof(text), "%.*e", count - 1, magnitude);
    std::string mantissa(text, std::strchr(text, 'e'));
    mantissa.erase(std::remove(mantissa.begin(), mantissa.end(), '.'),
                   mantissa.end());
    digits = std::stoll(mantissa);
    exponent = std::atoi(std::strchr(text, 'e') + 1) - (count - 1);
    double decimal;
    if (readsBack(digits, exponent, decimal))
      break;
    digits += decimal < magnitude ? 1 : -1;
    if (readsBack(digits, exponent, decimal))
      break;
  }
  while (digits % 10 == 0) {
    digits /= 10;
    ++exponent;
  }
  std::string digitText = std::to_string(digits);
  int point = int(digitText.size()) + exponent; // digits before the point
  int scale = point - 1;
  std::string scientific =
      digitText.substr(0, 1) +
      (digitText.size() > 1 ? "." + digitText.substr(1) : "") +
      (scale < 0 ? "e-" : "e+") + (std::abs(scale) < 10 ? "0" : "") +
      std::to_string(std::abs(scale));
  std::string fixed;
  if (exponent >= 0) {
    // A decimal with no fraction reads back only as a whole number.
    char whole[64];
    std::snprintf(whole, sizeof(whole), "%.0f", magnitude);
    fixed = whole;
  } else if (point > 0) {
    fixed = digitText.substr(0, point) + "." + digitText.substr(point);
  } else {
    fixed = "0." + std::string(-point, '0') + digitText;
  }
  std::string text = fixed.size() <= scientific.size() ? fixed : scientific;
  return withPoint((value < 0 ? "-" : "") + text);
}

// The element types of a buffer.
enum class Element { F32, F16, BF16, I32 };

struct Binding {
  bool isScalar;
  Element element;      // buffer
  id<MTLBuffer> buffer; // buffer
  long long count;      // buffer
  int32_t scalar;       // i32 scalar
};

template <typename T>
id<MTLBuffer> newBuffer(id<MTLDevice> device, const std::vector<T> &values) {
  id<MTLBuffer> buffer =
      [device newBufferWithBytes:values.data()
                          length:values.size() * sizeof(T)
                         options:MTLResourceStorageModeShared];
  if (!buffer)
    fail("cannot allocate a buffer of " +
         std::to_string(values.size() * sizeof(T)) + " bytes");
  return buffer;
}

std::string formatElement(const Binding &binding, long long j) {
  const void *contents = binding.buffer.contents;
  switch (binding.element) {
  case Element::F32:
    return formatFloat(static_cast<const float *>(contents)[j]);
  case Element::F16:
    return formatNarrow(static_cast<const uint16_t *>(contents)[j], kHalf);
  case Element::BF16:
    return formatNarrow(static_cast<const uint16_t *>(contents)[j], kBfloat);
  case Element::I32:
    return std::to_string(static_cast<const int32_t *>(contents)[j]);
  }
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 5)
      fail("usage: run-grid <file.metallib> <kernel> <threadgroups> "
           "<threads-per-group> <arg>...");
    long long groups, threads;
    if (!parseInt(argv[3], groups) || groups <= 0 || !parseInt(argv[4], threads) ||
        threads <= 0)
      fail("threadgroups and threads-per-group must be positive integers");

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device)
      fail("no Metal GPU found");
    std::fprintf(stderr, "GPU: %s\n", device.name.UTF8String);

    NSError *error = nil;
    NSURL *url = [NSURL fileURLWithPath:@(argv[1])];
    id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
    if (!library)
      fail(std::string("cannot load library: ") + error.localizedDescription.UTF8String);
    id<MTLFunction> function = [library newFunctionWithName:@(argv[2])];
    if (!function)
      fail(std::string("kernel '") + argv[2] + "' not found");
    id<MTLComputePipelineState> pipeline =
        [device newComputePipelineStateWithFunction:function error:&error];
    if (!pipeline)
      fail(std::string("cannot create pipeline: ") + error.localizedDescription.UTF8String);
    if (threads > (long long)pipeline.maxTotalThreadsPerThreadgroup)
      fail(std::to_string(threads) + " threads per group exceeds the limit of " +
           std::to_string(pipeline.maxTotalThreadsPerThreadgroup));

    std::vector<Binding> bindings;
    for (int a = 5; a < argc; ++a) {
      std::string spec = argv[a];
      size_t typeEnd = spec.find(':');
      std::string type = spec.substr(0, typeEnd);
      size_t countEnd = typeEnd == std::string::npos
                            ? std::string::npos
                            : spec.find(':', typeEnd + 1);
      long long value;
      if (type == "i32" && typeEnd != std::string::npos &&
          countEnd == std::string::npos) {
        if (!parseInt(spec.substr(4), value) || value < INT32_MIN || value > INT32_MAX)
          fail("bad integer '" + spec + "'");
        bindings.push_back({true, Element::I32, nil, 0, int32_t(value)});
        continue;
      }
      if (type != "f32" && type != "f16" && type != "bf16" && type != "i32")
        fail("bad argument '" + spec + "'");
      if (countEnd == std::string::npos ||
          !parseInt(spec.substr(typeEnd + 1, countEnd - typeEnd - 1), value) ||
          value <= 0)
        fail("bad " + type + " buffer '" + spec + "'");
      std::string init = spec.substr(countEnd + 1);
      Binding binding = {false, Element::F32, nil, value, 0};
      if (type == "f32") {
        binding.buffer = newBuffer(device, initialValues(value, init));
      } else if (type == "f16") {
        binding.element = Element::F16;
        binding.buffer =
            newBuffer(device, narrowInitialValues(value, init, kHalf, spec));
      } else if (type == "bf16") {
        binding.element = Element::BF16;
        binding.buffer =
            newBuffer(device, narrowInitialValues(value, init, kBfloat, spec));
      } else {
        binding.element = Element::I32;
        binding.buffer =
            newBuffer(device, integerInitialValues(value, init, spec));
      }
      bindings.push_back(binding);
    }

    id<MTLCommandBuffer> commands = [[device newCommandQueue] commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    for (size_t i = 0; i < bindings.size(); ++i) {
      if (bindings[i].isScalar)
        [encoder setBytes:&bindings[i].scalar length:sizeof(int32_t) atIndex:i];
      else
        [encoder setBuffer:bindings[i].buffer offset:0 atIndex:i];
    }
    [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.error)
      fail(commands.error.localizedDescription.UTF8String);

    for (size_t i = 0; i < bindings.size(); ++i) {
      if (bindings[i].isScalar)
        continue;
      for (long long j = 0; j < bindings[i].count; ++j)
        std::printf("arg%zu[%lld] = %s\n", i, j,
                    formatElement(bindings[i], j).c_str());
    }
  }
  return 0;
}
