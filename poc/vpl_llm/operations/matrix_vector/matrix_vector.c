/*
 * Phase 1: Matrix-Vector Multiplication (y = Wx + b)
 * Input for Stage 1 (extractor.py)
 * Location: poc/vpl_llm/operations/matrix_vector/matrix_vector.c
 */

int main() {
    float W00 = 2.0;
    float W01 = -1.5;
    float W10 = 0.5;
    float W11 = 3.0;

    float x0 = 4.0;
    float x1 = 2.0;

    float b0 = 1.0;
    float b1 = -0.5;

    float y0 = 0.0;
    float y1 = 0.0;

    // Affine update: y = Wx + b
    y0 = W00 * x0 + W01 * x1 + b0;
    y1 = W10 * x0 + W11 * x1 + b1;

    return 0;
}
