// Unit tests for text_format: unit boundaries and escaping.

#include "test_harness.h"
#include "text_format.h"

namespace {

using namespace mlx_perf;

// --- positive ---

void should_format_sub_millisecond_durations_in_microseconds() {
  EXPECT_TRUE(format_microseconds(412.34) == "412.3 µs");
}

void should_format_durations_from_one_millisecond_in_milliseconds() {
  EXPECT_TRUE(format_microseconds(1240.0) == "1.24 ms");
}

void should_format_byte_sizes_with_binary_units() {
  EXPECT_TRUE(format_bytes(512) == "512 B");
  EXPECT_TRUE(format_bytes(3584) == "3.5 KiB");
  EXPECT_TRUE(format_bytes(1258291) == "1.2 MiB");
  EXPECT_TRUE(format_bytes(40716289966ull) == "37.92 GiB");
  EXPECT_TRUE(format_bytes((1ull << 30) - 1) == "1024.0 MiB");
  EXPECT_TRUE(format_bytes(1ull << 30) == "1.00 GiB");
}

void should_escape_every_html_special_character() {
  EXPECT_TRUE(escape_html_text("<a href=\"x\">&'</a>") ==
              "&lt;a href=&quot;x&quot;&gt;&amp;&#39;&lt;/a&gt;");
}

void should_turn_real_newlines_into_dot_line_breaks() {
  EXPECT_TRUE(escape_dot_text("A\nMatMul") == "A\\nMatMul");
  EXPECT_TRUE(escape_dot_text("say \"hi\"\\") == "say \\\"hi\\\"\\\\");
}

void should_percent_encode_a_file_name_for_a_link() {
  EXPECT_TRUE(encode_url_path_segment("bundle_v2#fast?.html") == "bundle_v2%23fast%3F.html");
  EXPECT_TRUE(encode_url_path_segment("50% faster") == "50%25%20faster");
  EXPECT_TRUE(encode_url_path_segment("plain-name_1.html") == "plain-name_1.html");
}

void should_compare_names_ignoring_ascii_case() {
  EXPECT_TRUE(are_equal_ignoring_case("Stock", "stock"));
  EXPECT_TRUE(!are_equal_ignoring_case("stock", "stocks"));
  EXPECT_TRUE(!are_equal_ignoring_case("stock", "custom"));
}

// --- edge / boundary ---

void should_switch_units_exactly_at_one_millisecond() {
  EXPECT_TRUE(format_microseconds(999.9) == "999.9 µs");
  EXPECT_TRUE(format_microseconds(1000.0) == "1.00 ms");
}

void should_switch_units_exactly_at_one_kibibyte() {
  EXPECT_TRUE(format_bytes(1023) == "1023 B");
  EXPECT_TRUE(format_bytes(1024) == "1.0 KiB");
}

void should_format_zero_values() {
  EXPECT_TRUE(format_microseconds(0.0) == "0.0 µs");
  EXPECT_TRUE(format_bytes(0) == "0 B");
  EXPECT_TRUE(escape_html_text("").empty());
}

// --- negative ---

void should_encode_and_compare_empty_names() {
  EXPECT_TRUE(encode_url_path_segment("").empty());
  EXPECT_TRUE(are_equal_ignoring_case("", ""));
}

void should_encode_every_byte_of_non_ascii_text() {
  EXPECT_TRUE(encode_url_path_segment("\xce\xb1") == "%CE%B1");  // "α"
}

void should_keep_the_sign_of_negative_durations_rather_than_hide_them() {
  // A negative duration is a measurement bug upstream; formatting must show
  // it plainly, not clamp it into a plausible-looking number.
  EXPECT_TRUE(format_microseconds(-5.0) == "-5.0 µs");
}

void should_neutralize_script_injection_in_html_text() {
  const std::string escaped = escape_html_text("<script>alert(1)</script>");
  EXPECT_TRUE(escaped.find('<') == std::string::npos);
}

} // namespace

void should_format_operation_counts_and_rates() {
  EXPECT_TRUE(format_operation_count(820e6) == "820 M");
  EXPECT_TRUE(format_operation_count(1.37e9) == "1.37 G");
  EXPECT_TRUE(format_operation_count(4.4e12) == "4.40 T");
  EXPECT_TRUE(format_bytes_per_second(266.0 * (1ull << 30)) == "266.0 GiB/s");
  EXPECT_TRUE(format_operations_per_second(25.4e12) == "25.4 TFLOP/s");
  EXPECT_TRUE(format_operations_per_second(512e9) == "512.0 GFLOP/s");
}

void should_switch_operation_units_exactly_at_each_thousand() {
  EXPECT_TRUE(format_operation_count(999'999) == "999999");
  EXPECT_TRUE(format_operation_count(1e6) == "1 M");
  EXPECT_TRUE(format_operation_count(1e9) == "1.00 G");
  EXPECT_TRUE(format_operations_per_second(1e12) == "1.0 TFLOP/s");
}

void should_format_zero_operations_and_rates() {
  EXPECT_TRUE(format_operation_count(0.0) == "0");
  EXPECT_TRUE(format_bytes_per_second(0.0) == "0.0 GiB/s");
  EXPECT_TRUE(format_operations_per_second(0.0) == "0.0 GFLOP/s");
}

void should_normalize_mangled_custom_kernel_names_and_leave_builtins_alone() {
  EXPECT_TRUE(
      normalize_custom_kernel_name(
          "custom_kernel_astro_family_qwen35_gated_delta_sequence_bfloat16_t_float_128_128_16_32_bfloat16_t") ==
      "astro_family_qwen35_gated_delta_sequence");
  EXPECT_TRUE(
      normalize_custom_kernel_name(
          "custom_kernel_astro_primitive_sorted_expert_gate_up_swiglu_4bit_token_rows_512_2048_32_8_bfloat16_t") ==
      "astro_primitive_sorted_expert_gate_up_swiglu_4bit_token_rows");
  EXPECT_TRUE(
      normalize_custom_kernel_name(
          "custom_kernel_astro_family_qwen35_topk_block_indices_512_1024_float_int32_tc_uint32_t") ==
      "astro_family_qwen35_topk_block_indices");
  EXPECT_TRUE(normalize_custom_kernel_name("custom_kernel_my_kernel_v2") == "my_kernel_v2");
  EXPECT_TRUE(normalize_custom_kernel_name("QuantizedMatmul") == "QuantizedMatmul");
  EXPECT_TRUE(normalize_custom_kernel_name("custom_kernel_") == "custom_kernel_");
}

int main() {
  return test_harness::run_all({
      TEST_CASE(should_format_sub_millisecond_durations_in_microseconds),
      TEST_CASE(should_format_durations_from_one_millisecond_in_milliseconds),
      TEST_CASE(should_format_byte_sizes_with_binary_units),
      TEST_CASE(should_escape_every_html_special_character),
      TEST_CASE(should_turn_real_newlines_into_dot_line_breaks),
      TEST_CASE(should_percent_encode_a_file_name_for_a_link),
      TEST_CASE(should_compare_names_ignoring_ascii_case),
      TEST_CASE(should_switch_units_exactly_at_one_millisecond),
      TEST_CASE(should_switch_units_exactly_at_one_kibibyte),
      TEST_CASE(should_format_zero_values),
      TEST_CASE(should_encode_and_compare_empty_names),
      TEST_CASE(should_encode_every_byte_of_non_ascii_text),
      TEST_CASE(should_keep_the_sign_of_negative_durations_rather_than_hide_them),
      TEST_CASE(should_neutralize_script_injection_in_html_text),
      TEST_CASE(should_format_operation_counts_and_rates),
      TEST_CASE(should_switch_operation_units_exactly_at_each_thousand),
      TEST_CASE(should_format_zero_operations_and_rates),
      TEST_CASE(should_normalize_mangled_custom_kernel_names_and_leave_builtins_alone),
  });
}
