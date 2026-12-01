module mac (
    input  wire signed [7:0] a,
    input  wire signed [7:0] b,
    input  wire signed [31:0] acc,
    output wire signed [15:0] product,
    output wire signed [31:0] sum
);
    wire signed [31:0] extended_product;
    assign product = a * b;
    assign extended_product = {{16{product[15]}}, product};
    assign sum = acc + extended_product;
endmodule
