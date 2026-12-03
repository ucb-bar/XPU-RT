/* k_lat<R>: R dependent chains; build with -DPAD=<floats of __local> to limit co-resident work-groups */
__kernel void k_lat1(__global float *in, __global float *out, __read_only image2d_t img, __constant float4 *cst, int n)
{
    __local float pad[PAD]; int g = get_global_id(0), l = get_local_id(0);
    float a = in[g & 255] * 1e-3f + 0.999f, b = in[(g + 1) & 255] * 1e-4f;
    float x0 = in[(g + 0) & 4095];
    for (int r = 0; r < n; r++) {
        x0 = x0 * a + b;
    }
    pad[l] = x0; barrier(CLK_LOCAL_MEM_FENCE);
    out[g] = pad[(l + 1) % 64] + pad[PAD - 1 - l];
}
__kernel void k_lat2(__global float *in, __global float *out, __read_only image2d_t img, __constant float4 *cst, int n)
{
    __local float pad[PAD]; int g = get_global_id(0), l = get_local_id(0);
    float a = in[g & 255] * 1e-3f + 0.999f, b = in[(g + 1) & 255] * 1e-4f;
    float x0 = in[(g + 0) & 4095]; float x1 = in[(g + 1) & 4095];
    for (int r = 0; r < n; r++) {
        x0 = x0 * a + b; x1 = x1 * a + b;
    }
    pad[l] = x0; barrier(CLK_LOCAL_MEM_FENCE);
    out[g] = pad[(l + 1) % 64] + pad[PAD - 1 - l] + x1;
}
__kernel void k_lat4(__global float *in, __global float *out, __read_only image2d_t img, __constant float4 *cst, int n)
{
    __local float pad[PAD]; int g = get_global_id(0), l = get_local_id(0);
    float a = in[g & 255] * 1e-3f + 0.999f, b = in[(g + 1) & 255] * 1e-4f;
    float x0 = in[(g + 0) & 4095]; float x1 = in[(g + 1) & 4095]; float x2 = in[(g + 2) & 4095]; float x3 = in[(g + 3) & 4095];
    for (int r = 0; r < n; r++) {
        x0 = x0 * a + b; x1 = x1 * a + b; x2 = x2 * a + b; x3 = x3 * a + b;
    }
    pad[l] = x0; barrier(CLK_LOCAL_MEM_FENCE);
    out[g] = pad[(l + 1) % 64] + pad[PAD - 1 - l] + x1 + x2 + x3;
}
__kernel void k_lat8(__global float *in, __global float *out, __read_only image2d_t img, __constant float4 *cst, int n)
{
    __local float pad[PAD]; int g = get_global_id(0), l = get_local_id(0);
    float a = in[g & 255] * 1e-3f + 0.999f, b = in[(g + 1) & 255] * 1e-4f;
    float x0 = in[(g + 0) & 4095]; float x1 = in[(g + 1) & 4095]; float x2 = in[(g + 2) & 4095]; float x3 = in[(g + 3) & 4095]; float x4 = in[(g + 4) & 4095]; float x5 = in[(g + 5) & 4095]; float x6 = in[(g + 6) & 4095]; float x7 = in[(g + 7) & 4095];
    for (int r = 0; r < n; r++) {
        x0 = x0 * a + b; x1 = x1 * a + b; x2 = x2 * a + b; x3 = x3 * a + b; x4 = x4 * a + b; x5 = x5 * a + b; x6 = x6 * a + b; x7 = x7 * a + b;
    }
    pad[l] = x0; barrier(CLK_LOCAL_MEM_FENCE);
    out[g] = pad[(l + 1) % 64] + pad[PAD - 1 - l] + x1 + x2 + x3 + x4 + x5 + x6 + x7;
}
