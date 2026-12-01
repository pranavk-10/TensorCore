module sync_fifo #(
    parameter WIDTH = 37,
    parameter DEPTH = 4
) (
    input wire clk, resetn,
    input wire in_valid,
    output wire in_ready,
    input wire [WIDTH-1:0] in_data,
    output wire out_valid,
    input wire out_ready,
    output wire [WIDTH-1:0] out_data
);
    function integer bits_for;
        input integer value;
        integer n;
        begin
            bits_for = 1;
            for (n = value-1; n > 1; n = n >> 1)
                bits_for = bits_for + 1;
        end
    endfunction
    localparam PTR_WIDTH = bits_for(DEPTH);
    localparam COUNT_WIDTH = bits_for(DEPTH+1);
    reg [WIDTH-1:0] storage [0:DEPTH-1];
    reg [PTR_WIDTH-1:0] rd_ptr, wr_ptr;
    reg [COUNT_WIDTH-1:0] count;
    wire pop = out_ready && out_valid;
    wire push = in_valid && in_ready;
    assign out_valid = count != 0;
    assign in_ready = (count < DEPTH) || pop;
    assign out_data = storage[rd_ptr];

    always @(posedge clk) begin
        if (push && resetn)
            storage[wr_ptr] <= in_data;
    end
    always @(posedge clk or negedge resetn) begin
        if (!resetn) begin
            rd_ptr <= 0;
            wr_ptr <= 0;
            count <= 0;
        end else begin
            case ({push,pop})
                2'b10: count <= count + 1'b1;
                2'b01: count <= count - 1'b1;
                default: ;
            endcase
            if (push) wr_ptr <= wr_ptr == DEPTH-1 ? 0 : wr_ptr + 1'b1;
            if (pop) rd_ptr <= rd_ptr == DEPTH-1 ? 0 : rd_ptr + 1'b1;
        end
    end
endmodule
