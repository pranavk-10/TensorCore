module requantize (
    input wire signed [31:0] sum, bias,
    input wire bias_en, relu_en, int8_en,
    input wire [30:0] multiplier,
    input wire [5:0] shift,
    output reg [31:0] result
);
    wire signed [31:0] biased = bias_en ? sum + bias : sum;
    wire signed [31:0] activation = (relu_en && biased[31]) ? 32'sd0 : biased;
    wire signed [63:0] scaled = activation * $signed({1'b0,multiplier});
    wire [63:0] magnitude = scaled[63] ? -scaled : scaled;
    reg [63:0] rounded;
    reg [7:0] byte_result;
    always @* begin
        rounded = magnitude;
        if (shift != 0)
            rounded = (magnitude + (64'd1 << (shift - 1'b1))) >> shift;
        if (scaled[63])
            byte_result = rounded >= 128 ? 8'h80 : -rounded[7:0];
        else
            byte_result = rounded > 127 ? 8'h7f : rounded[7:0];
        result = int8_en ? {{24{byte_result[7]}}, byte_result} : activation;
    end
endmodule
