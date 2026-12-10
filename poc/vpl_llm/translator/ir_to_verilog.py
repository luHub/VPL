"""
Phase 2: Hardware IR -> Synthesizable Verilog RTL & Self-Checking Testbench
Lowers hardware_ir.json into matrix_vector.v (Q8.8 fixed-point MAC array + VPL FSM)
and matrix_vector_tb.v (IEEE-1364 Verilog-2005 compliant testbench exporting digital_simulation.json).

Location: poc/vpl_llm/translator/ir_to_verilog.py
"""

import json
from pathlib import Path


def _verilog_signed_literal(val: int, bits: int = 16) -> str:
    """Format a Python signed integer as standard Verilog-2005 literal (e.g., -16'sd384)."""
    if val < 0:
        return f"-{bits}'sd{abs(int(val))}"
    return f"{bits}'sd{int(val)}"


def generate_verilog_from_ir(ir_path: Path, output_dir: Path) -> tuple[Path, Path]:
    with ir_path.open("r", encoding="utf-8") as f:
        ir = json.load(f)

    rows = ir["dimensions"]["rows"]
    cols = ir["dimensions"]["cols"]
    W_q = ir["tensors"]["W_q"]
    x_q = ir["tensors"]["x_q"]
    b_q = ir["tensors"]["b_q"]
    frac_bits = ir["quantization"]["fractional_bits"]

    output_dir.mkdir(parents=True, exist_ok=True)
    v_path = output_dir / "matrix_vector.v"
    tb_path = output_dir / "matrix_vector_tb.v"

    # Build synthesizable Verilog module mirroring VPL control states (S_IDLE -> S_COMPUTE -> S_HALT)
    w_ports = ",\n".join(
        f"    input  wire signed [15:0] w_{r}_{c}"
        for r in range(rows)
        for c in range(cols)
    )
    x_ports = ",\n".join(f"    input  wire signed [15:0] x_{c}" for c in range(cols))
    b_ports = ",\n".join(f"    input  wire signed [15:0] b_{r}" for r in range(rows))
    y_ports = ",\n".join(f"    output reg  signed [15:0] y_{r}" for r in range(rows))

    mac_lines = []
    for r in range(rows):
        terms = " + ".join(f"(w_{r}_{c} * x_{c})" for c in range(cols))
        mac_lines.append(
            f"                    acc_{r} = ({terms}) + ({{{{8{{b_{r}[15]}}}}, b_{r}, 8'd0}});"
        )
        mac_lines.append(f"                    y_{r} <= acc_{r}[23:8];")

    acc_decls = "\n".join(f"    reg signed [31:0] acc_{r};" for r in range(rows))
    y_resets = "\n".join(f"            y_{r} <= 16'sd0;" for r in range(rows))

    verilog_src = f"""// Auto-generated from hardware_ir.json (VPL Phase 2 Digital Backend)
module matrix_vector (
    input  wire clk,
    input  wire rst,
    input  wire start,
{w_ports},
{x_ports},
{b_ports},
{y_ports},
    output reg  done
);
    localparam [1:0] S_IDLE    = 2'b00;
    localparam [1:0] S_COMPUTE = 2'b01;
    localparam [1:0] S_HALT    = 2'b10;

    reg [1:0] state;
{acc_decls}

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state <= S_IDLE;
            done  <= 1'b0;
{y_resets}
        end else begin
            case (state)
                S_IDLE: begin
                    done <= 1'b0;
                    if (start)
                        state <= S_COMPUTE;
                end
                S_COMPUTE: begin
{chr(10).join(mac_lines)}
                    state <= S_HALT;
                end
                S_HALT: begin
                    done <= 1'b1;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
"""

    # Build IEEE-1364 Verilog-2005 compliant testbench (declare regs first, assign in initial)
    tb_w_decls = "\n".join(
        f"    reg signed [15:0] w_{r}_{c};"
        for r in range(rows)
        for c in range(cols)
    )
    tb_x_decls = "\n".join(f"    reg signed [15:0] x_{c};" for c in range(cols))
    tb_b_decls = "\n".join(f"    reg signed [15:0] b_{r};" for r in range(rows))
    tb_y_decls = "\n".join(f"    wire signed [15:0] y_{r};" for r in range(rows))

    tb_inits = []
    for r in range(rows):
        for c in range(cols):
            tb_inits.append(f"        w_{r}_{c} = {_verilog_signed_literal(W_q[r][c])};")
    for c in range(cols):
        tb_inits.append(f"        x_{c} = {_verilog_signed_literal(x_q[c])};")
    for r in range(rows):
        tb_inits.append(f"        b_{r} = {_verilog_signed_literal(b_q[r])};")

    port_conns = [
        "        .clk(clk),",
        "        .rst(rst),",
        "        .start(start),",
    ]
    for r in range(rows):
        for c in range(cols):
            port_conns.append(f"        .w_{r}_{c}(w_{r}_{c}),")
    for c in range(cols):
        port_conns.append(f"        .x_{c}(x_{c}),")
    for r in range(rows):
        port_conns.append(f"        .b_{r}(b_{r}),")
    for r in range(rows):
        port_conns.append(f"        .y_{r}(y_{r}),")
    port_conns.append("        .done(done)")

    y_int_fmt = ", ".join(["%0d"] * rows)
    y_int_args = ", ".join(f"y_{r}" for r in range(rows))
    y_flt_fmt = ", ".join(["%0.6f"] * rows)
    y_flt_args = ", ".join(f"$itor(y_{r}) / {float(1 << frac_bits)}" for r in range(rows))

    tb_src = f"""`timescale 1ns/1ps
module matrix_vector_tb;
    reg clk;
    reg rst;
    reg start;
    wire done;
    integer fd;

{tb_w_decls}
{tb_x_decls}
{tb_b_decls}
{tb_y_decls}

    matrix_vector dut (
{chr(10).join(port_conns)}
    );

    always #5 clk = ~clk;

    initial begin
        clk = 0;
        rst = 1;
        start = 0;
{chr(10).join(tb_inits)}

        #12 rst = 0;
        #10 start = 1;
        #10 start = 0;
        wait(done == 1'b1);
        #10;
        fd = $fopen("../../results/digital_simulation.json", "w");
        $fwrite(fd, "{{\\n");
        $fwrite(fd, "  \\"backend\\": \\"verilog_q8_8\\",\\n");
        $fwrite(fd, "  \\"output_y_fixed\\": [{y_int_fmt}],\\n", {y_int_args});
        $fwrite(fd, "  \\"output_y_float\\": [{y_flt_fmt}]\\n", {y_flt_args});
        $fwrite(fd, "}}\\n");
        $fclose(fd);
        $display("Verilog simulation complete: y = [{y_flt_fmt}]", {y_flt_args});
        $finish;
    end
endmodule
"""

    v_path.write_text(verilog_src, encoding="utf-8")
    tb_path.write_text(tb_src, encoding="utf-8")
    return v_path, tb_path


if __name__ == "__main__":
    poc_root = Path(__file__).resolve().parent.parent
    ir_in = poc_root / "programs" / "matrix_vector" / "hardware_ir.json"
    out_dir = poc_root / "programs" / "matrix_vector"
    v_file, tb_file = generate_verilog_from_ir(ir_in, out_dir)
    print(f"Generated {v_file} and {tb_file}")
