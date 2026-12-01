module pe (
    input wire clk, resetn, step, flush, clear,
    input wire signed [7:0] a_in, b_in,
    input wire a_valid, b_valid,
    output reg signed [7:0] a_out, b_out,
    output reg a_out_valid, b_out_valid,
    output reg signed [31:0] acc,
    output wire mac_valid
);
    wire signed [31:0] next_acc;
    assign mac_valid = step && !flush && !clear && a_valid && b_valid;
    mac arithmetic (.a(a_in), .b(b_in), .acc(acc), .product(), .sum(next_acc));

    always @(posedge clk or negedge resetn) begin
        if (!resetn) begin
            a_out <= 0;
            b_out <= 0;
            a_out_valid <= 0;
            b_out_valid <= 0;
            acc <= 0;
        end else begin
            if (clear)
                acc <= 0;
            else if (mac_valid)
                acc <= next_acc;
            if (flush || clear) begin
                a_out_valid <= 0;
                b_out_valid <= 0;
            end else if (step) begin
                a_out <= a_in;
                b_out <= b_in;
                a_out_valid <= a_valid;
                b_out_valid <= b_valid;
            end
        end
    end
endmodule
