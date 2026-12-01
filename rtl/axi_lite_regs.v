module axi_lite_regs (
    input wire clk, resetn,
    input wire [15:0] s_awaddr, s_araddr,
    input wire [2:0] s_awprot, s_arprot,
    input wire s_awvalid, s_wvalid, s_bready, s_arvalid, s_rready,
    input wire [31:0] s_wdata,
    input wire [3:0] s_wstrb,
    output wire s_awready, s_wready, s_arready,
    output reg s_bvalid, s_rvalid,
    output reg [1:0] s_bresp, s_rresp,
    output reg [31:0] s_rdata,
    output wire wr_fire,
    output reg [15:0] wr_addr,
    output reg [31:0] wr_data,
    output reg [3:0] wr_strb,
    input wire [1:0] wr_resp,
    input wire [31:0] rd_data,
    input wire [1:0] rd_resp
);
    reg have_aw, have_w;
    assign s_awready = resetn && !have_aw && !s_bvalid;
    assign s_wready = resetn && !have_w && !s_bvalid;
    assign s_arready = resetn && !s_rvalid;
    assign wr_fire = have_aw && have_w && !s_bvalid;
    // AR is decoded internally and captured on the handshake edge.
    always @(posedge clk or negedge resetn) begin
        if (!resetn) begin
            have_aw <= 0;
            have_w <= 0;
            wr_addr <= 0;
            wr_data <= 0;
            wr_strb <= 0;
            s_bvalid <= 0;
            s_bresp <= 0;
            s_rvalid <= 0;
            s_rresp <= 0;
            s_rdata <= 0;
        end else begin
            if (s_awready && s_awvalid) begin
                wr_addr <= s_awaddr;
                have_aw <= 1;
            end
            if (s_wready && s_wvalid) begin
                wr_data <= s_wdata;
                wr_strb <= s_wstrb;
                have_w <= 1;
            end
            if (wr_fire) begin
                s_bresp <= wr_resp;
                s_bvalid <= 1;
                have_aw <= 0;
                have_w <= 0;
            end else if (s_bready)
                s_bvalid <= 0;
            if (s_arready && s_arvalid) begin
                s_rdata <= rd_data;
                s_rresp <= rd_resp;
                s_rvalid <= 1;
            end else if (s_rready)
                s_rvalid <= 0;
        end
    end
endmodule
