module systolic_array #(
    parameter P = 4
) (
    input wire clk, resetn, step, flush, clear,
    input wire [P*8-1:0] west, north,
    input wire [P-1:0] west_valid, north_valid,
    output wire [P*P*32-1:0] sums,
    output wire [P*P-1:0] mac_valid
);
    wire [P*P*8-1:0] east, south;
    wire [P*P-1:0] east_valid, south_valid;
    genvar row, col;
    generate
        for (row = 0; row < P; row = row + 1) begin : rows
            for (col = 0; col < P; col = col + 1) begin : columns
                localparam IDX = row*P+col;
                wire [7:0] a, b;
                wire va, vb;
                if (col == 0) begin : west_boundary
                    assign a = west[row*8+:8];
                    assign va = west_valid[row];
                end else begin : west_neighbor
                    assign a = east[(IDX-1)*8+:8];
                    assign va = east_valid[IDX-1];
                end
                if (row == 0) begin : north_boundary
                    assign b = north[col*8+:8];
                    assign vb = north_valid[col];
                end else begin : north_neighbor
                    assign b = south[(IDX-P)*8+:8];
                    assign vb = south_valid[IDX-P];
                end
                pe element (
                    .clk(clk), .resetn(resetn), .step(step), .flush(flush), .clear(clear),
                    .a_in(a), .b_in(b), .a_valid(va), .b_valid(vb),
                    .a_out(east[IDX*8+:8]), .b_out(south[IDX*8+:8]),
                    .a_out_valid(east_valid[IDX]), .b_out_valid(south_valid[IDX]),
                    .acc(sums[IDX*32+:32]), .mac_valid(mac_valid[IDX])
                );
            end
        end
    endgenerate
endmodule
