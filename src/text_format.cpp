#include "text_format.h"

#include <cctype>
#include <cstdio>
#include <string_view>

namespace mlx_perf {
namespace {

constexpr double MICROSECONDS_PER_MILLISECOND = 1000.0;
constexpr double BYTES_PER_KIBIBYTE = 1024.0;
constexpr double BYTES_PER_MEBIBYTE = 1024.0 * 1024.0;
constexpr double BYTES_PER_GIBIBYTE = 1024.0 * BYTES_PER_MEBIBYTE;

} // namespace

std::string format_microseconds(double duration_microseconds) {
  char formatted_duration[48];
  if (duration_microseconds >= MICROSECONDS_PER_MILLISECOND) {
    std::snprintf(
        formatted_duration, sizeof(formatted_duration), "%.2f ms",
        duration_microseconds / MICROSECONDS_PER_MILLISECOND);
  } else {
    std::snprintf(
        formatted_duration, sizeof(formatted_duration), "%.1f µs",
        duration_microseconds);
  }
  return formatted_duration;
}

std::string format_operation_count(double operation_count) {
  char formatted_count[48];
  if (operation_count >= 1e12) {
    std::snprintf(formatted_count, sizeof(formatted_count), "%.2f T", operation_count / 1e12);
  } else if (operation_count >= 1e9) {
    std::snprintf(formatted_count, sizeof(formatted_count), "%.2f G", operation_count / 1e9);
  } else if (operation_count >= 1e6) {
    std::snprintf(formatted_count, sizeof(formatted_count), "%.0f M", operation_count / 1e6);
  } else {
    std::snprintf(formatted_count, sizeof(formatted_count), "%.0f", operation_count);
  }
  return formatted_count;
}

std::string format_bytes_per_second(double bytes_per_second) {
  char formatted_rate[48];
  std::snprintf(formatted_rate, sizeof(formatted_rate), "%.1f GiB/s",
                bytes_per_second / BYTES_PER_GIBIBYTE);
  return formatted_rate;
}

std::string format_operations_per_second(double operations_per_second) {
  char formatted_rate[48];
  if (operations_per_second >= 1e12) {
    std::snprintf(formatted_rate, sizeof(formatted_rate), "%.1f TFLOP/s", operations_per_second / 1e12);
  } else {
    std::snprintf(formatted_rate, sizeof(formatted_rate), "%.1f GFLOP/s", operations_per_second / 1e9);
  }
  return formatted_rate;
}

std::string format_bytes(std::size_t byte_count) {
  char formatted_size[48];
  const double byte_amount = static_cast<double>(byte_count);
  if (byte_amount >= BYTES_PER_GIBIBYTE) {
    // Two decimals: wired memory and its limit are tens of GiB, and a
    // release of a few hundred MiB must still show.
    std::snprintf(
        formatted_size, sizeof(formatted_size), "%.2f GiB",
        byte_amount / BYTES_PER_GIBIBYTE);
  } else if (byte_amount >= BYTES_PER_MEBIBYTE) {
    std::snprintf(
        formatted_size, sizeof(formatted_size), "%.1f MiB",
        byte_amount / BYTES_PER_MEBIBYTE);
  } else if (byte_amount >= BYTES_PER_KIBIBYTE) {
    std::snprintf(
        formatted_size, sizeof(formatted_size), "%.1f KiB",
        byte_amount / BYTES_PER_KIBIBYTE);
  } else {
    std::snprintf(formatted_size, sizeof(formatted_size), "%zu B", byte_count);
  }
  return formatted_size;
}

std::string escape_html_text(const std::string& raw_text) {
  std::string escaped_text;
  escaped_text.reserve(raw_text.size());
  for (const char letter : raw_text) {
    switch (letter) {
      case '&': escaped_text += "&amp;"; break;
      case '<': escaped_text += "&lt;"; break;
      case '>': escaped_text += "&gt;"; break;
      case '"': escaped_text += "&quot;"; break;
      case '\'': escaped_text += "&#39;"; break;
      default: escaped_text += letter;
    }
  }
  return escaped_text;
}

std::string escape_json_text(const std::string& raw_text) {
  std::string escaped_text;
  escaped_text.reserve(raw_text.size());
  for (const char letter : raw_text) {
    switch (letter) {
      case '"': escaped_text += "\\\""; break;
      case '\\': escaped_text += "\\\\"; break;
      case '\n': escaped_text += "\\n"; break;
      case '\r': escaped_text += "\\r"; break;
      case '\t': escaped_text += "\\t"; break;
      default:
        if (static_cast<unsigned char>(letter) < 0x20) {
          char unicode_escape[8];
          std::snprintf(unicode_escape, sizeof(unicode_escape), "\\u%04x",
                        static_cast<unsigned char>(letter));
          escaped_text += unicode_escape;
        } else {
          escaped_text += letter;
        }
    }
  }
  return escaped_text;
}

std::string escape_dot_text(const std::string& raw_text) {
  std::string escaped_text;
  escaped_text.reserve(raw_text.size());
  for (const char letter : raw_text) {
    // A real newline becomes DOT's own line-break escape, so callers build
    // multi-line labels with '\n' and never hand-write DOT escapes.
    if (letter == '\n') {
      escaped_text += "\\n";
      continue;
    }
    if (letter == '"' || letter == '\\') {
      escaped_text += '\\';
    }
    escaped_text += letter;
  }
  return escaped_text;
}

std::string encode_url_path_segment(const std::string& raw_text) {
  static constexpr char HEX_DIGITS[] = "0123456789ABCDEF";
  std::string encoded_text;
  for (const char letter : raw_text) {
    const unsigned char byte_value = static_cast<unsigned char>(letter);
    const bool is_unreserved = std::isalnum(byte_value) || letter == '-' || letter == '.' ||
                               letter == '_' || letter == '~';
    if (is_unreserved) {
      encoded_text += letter;
    } else {
      encoded_text += '%';
      encoded_text += HEX_DIGITS[byte_value >> 4];
      encoded_text += HEX_DIGITS[byte_value & 0x0F];
    }
  }
  return encoded_text;
}

bool are_equal_ignoring_case(const std::string& first_name, const std::string& second_name) {
  if (first_name.size() != second_name.size()) {
    return false;
  }
  for (std::size_t letter_index = 0; letter_index < first_name.size(); ++letter_index) {
    if (std::tolower(static_cast<unsigned char>(first_name[letter_index])) !=
        std::tolower(static_cast<unsigned char>(second_name[letter_index]))) {
      return false;
    }
  }
  return true;
}

std::string normalize_custom_kernel_name(const std::string& raw_name) {
  constexpr std::string_view CUSTOM_PREFIX = "custom_kernel_";
  if (raw_name.rfind(CUSTOM_PREFIX, 0) != 0 || raw_name.size() <= CUSTOM_PREFIX.size()) {
    return raw_name;
  }
  std::string_view stem(raw_name);
  stem.remove_prefix(CUSTOM_PREFIX.size());

  // MLX appends template dtype and constant parameters after the kernel's
  // base name; trim at the first dtype specialization token.
  static constexpr std::string_view DTYPE_MARKERS[] = {
      "_bfloat16_t", "_float16_t", "_float32_t", "_float_", "_uint32_t",
      "_int32_t",    "_uint16_t",  "_int16_t",   "_uint64_t", "_int64_t",
      "_uint8_t",    "_int8_t",    "_half_",     "_bool_",
  };
  std::size_t trim_at = std::string_view::npos;
  for (const std::string_view marker : DTYPE_MARKERS) {
    const std::size_t found_at = stem.find(marker);
    if (found_at != std::string_view::npos && found_at < trim_at) {
      trim_at = found_at;
    }
  }
  if (trim_at != std::string_view::npos) {
    stem = stem.substr(0, trim_at);
    // Drop pure-numeric template-dimension tokens right before the dtype list
    // (e.g. `_512_2048_32_8`), while preserving mixed tokens like `4bit` or `qwen35`.
    while (!stem.empty()) {
      const std::size_t last_underscore = stem.rfind('_');
      if (last_underscore == std::string_view::npos || last_underscore == 0) {
        break;
      }
      const std::string_view trailing_token = stem.substr(last_underscore + 1);
      bool all_digits = !trailing_token.empty();
      for (const char digit_char : trailing_token) {
        if (!std::isdigit(static_cast<unsigned char>(digit_char))) {
          all_digits = false;
          break;
        }
      }
      if (!all_digits) {
        break;
      }
      stem = stem.substr(0, last_underscore);
    }
  }
  return stem.empty() ? raw_name : std::string(stem);
}

} // namespace mlx_perf
