// #include "dequantization_utils.h"
// #include "memory_access_utils.h"
// #include "ds_kernel_utils.h"
// #include "quantization.h"
// #include "quantization_utils.h"
// #include "reduction_utils.h"
// // #include "nccl.h"
// #include <cuda_runtime.h> // 包含 CUDA 头文件
// #include <cuda_fp16.h>   // 包含 __half 定义

// #include <iostream>
// #include "reduction_utils.h"

// // #include "device.h"
// // #include "checks.h"

// // 假设的 CUDA 错误检查宏 (你需要根据你的项目定义或包含它)
// #define CUDACHECK(err)                                          \
//   do {                                                          \
//     cudaError_t result = (err);                                 \
//     if (result != cudaSuccess) {                                \
//       fprintf(stderr, "CUDA error: %s:%d: %s\n", __FILE__,       \
//               __LINE__, cudaGetErrorString(result));            \
//       exit(EXIT_FAILURE);  /* 或者抛出异常 */                    \
//     }                                                           \
//   } while (0)


// int main(){

//   cudaStream_t stream;
//   const int elems_per_chunk = 64 * 3; 
//   const int elems_per_group = 128; 

//   // cudaStreamCreate(&stream);
//   cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
//   // const int groups = 5;
//   const int nRanks = 4;
//   // const int paramCounts = 1 * groups; 
//   // int inputCount = groups * elems_per_group * nRanks;
//   float *h_input = (float*)malloc(elems_per_chunk * nRanks * sizeof(float));
//   float *h_output = (float*)malloc(elems_per_chunk * nRanks * sizeof(float));
//   // __nv_bfloat16 *h_input = (__nv_bfloat16*)malloc(elems_per_chunk * nRanks * sizeof(__nv_bfloat16));
//   // __nv_bfloat16 *h_output = (__nv_bfloat16*)malloc(elems_per_chunk * nRanks * sizeof(__nv_bfloat16));

//   for(int i = 0; i < elems_per_chunk * nRanks; i++){
//       h_input[i] = (float)i;
//   }

//   float* d_input;
//   int8_t* d_quant;
//   float* d_output;
//   float* params=nullptr;
//   const int in_num_bits = 8;
//   const int out_num_bits = 8;

//   cudaMallocAsync((void**)&d_input, nRanks * elems_per_chunk * sizeof(float), stream);
//   cudaMallocAsync((void**)&d_output, nRanks * elems_per_chunk * sizeof(float), stream);
//   cudaMallocAsync((void**)&d_quant, nRanks * elems_per_chunk * sizeof(float), stream);

//   cudaMemcpyAsync((void*)d_input, h_input, elems_per_chunk * nRanks * sizeof(float), cudaMemcpyHostToDevice, stream); 

//   launch_quant(d_quant, params, d_input, nRanks, elems_per_chunk, elems_per_group, in_num_bits, quantize::Type::Symmetric, stream);
//   // launch_swizzled_quant_ht(d_quant, params, d_input, num_bits, quantize::Type::Symmetric, nRanks, elems_per_chunk, elems_per_group, 1, 2, 2, stream);
//   // launch_dequantize_ht_kernel(d_output, d_quant, params, quantize::Type::Symmetric, num_bits, elems_per_group, elems_per_chunk, 
//   //   nRanks * elems_per_chunk, stream);
//   // launch_dequantize_ht_kernel(d_output, d_quant, params, quantize::Type::Symmetric, num_bits, elems_per_group, elems_per_chunk, 
//     // nRanks * elems_per_chunk, stream);
//   int8_t* d_requant;
//   cudaMallocAsync((void**)&d_requant, nRanks * elems_per_chunk * sizeof(float), stream);

//   const int64_t elems_per_in_quant_tensor = (elems_per_chunk + elems_per_group - 1) / elems_per_group * elems_per_group / (8 / in_num_bits) * 2;
//   const int elems_per_in_quant_group = elems_per_group / (8 / in_num_bits);
//   const int elems_per_out_quant_group = elems_per_group / (8 / out_num_bits);

//   launch_dequant_reduce_quant(d_requant, params, d_quant, params, 2, in_num_bits, out_num_bits, quantize::Type::Symmetric, 
//     elems_per_out_quant_group, elems_per_in_quant_tensor, elems_per_in_quant_group, stream);

//   const int64_t elems_per_out_quant_tensor = elems_per_chunk / (8 / out_num_bits);
//   // const int elems_per_quant_group = elems_per_group / (8 / num_bits);
  
//   launch_dequant_reduce(d_output, d_requant, params, 2, out_num_bits, quantize::Type::Symmetric, 
//     elems_per_out_quant_tensor, elems_per_out_quant_group, stream);
  
//   cudaMemcpyAsync(h_output, d_output, elems_per_chunk * nRanks * sizeof(float), cudaMemcpyDeviceToHost, stream);
//   cudaStreamSynchronize(stream);
  
//   for(int r=0;r<1;r++){
//     for(int i=0;i<elems_per_chunk;i++){
//         printf("org %f reduce: %f\n", (h_input[r*elems_per_chunk+i]),  (h_output[r*elems_per_chunk+i]));
//     }
//       printf("chunkid %d: \n", r);
//   }

// }
  