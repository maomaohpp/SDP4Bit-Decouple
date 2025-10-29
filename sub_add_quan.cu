#include "dequantization_utils.h"
#include "memory_access_utils.h"
#include "ds_kernel_utils.h"
#include "quantization.h"
#include "quantization_utils.h"
#include "reduction_utils.h"
// #include "nccl.h"
#include <cuda_runtime.h> // 包含 CUDA 头文件
#include <cuda_fp16.h>   // 包含 __half 定义

#include <iostream>
#include "reduction_utils.h"

// #include "device.h"
// #include "checks.h"

// 假设的 CUDA 错误检查宏 (你需要根据你的项目定义或包含它)
#define CUDACHECK(err)                                          \
  do {                                                          \
    cudaError_t result = (err);                                 \
    if (result != cudaSuccess) {                                \
      fprintf(stderr, "CUDA error: %s:%d: %s\n", __FILE__,       \
              __LINE__, cudaGetErrorString(result));            \
      exit(EXIT_FAILURE);  /* 或者抛出异常 */                    \
    }                                                           \
  } while (0)


int main(){

  cudaStream_t stream;
  const int elems_per_chunk = 32 * 19; 
  const int elems_per_group = 64; 
  const int groups_per_chunk_padding = (elems_per_chunk + elems_per_group - 1) / elems_per_group;
  const int elems_per_chunk_padding = groups_per_chunk_padding * elems_per_group;

  // cudaStreamCreate(&stream);
  cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
  // const int groups = 5;
  const int nRanks = 4;
  // const int paramCounts = 1 * groups; 
  // int inputCount = groups * elems_per_group * nRanks;
  // __nv_bfloat16 *h_input = (__nv_bfloat16*)malloc(elems_per_chunk * nRanks * sizeof(__nv_bfloat16));
  // __nv_bfloat16 *h_output = (__nv_bfloat16*)malloc(elems_per_chunk * nRanks * sizeof(__nv_bfloat16));

  // for(int i = 0; i < elems_per_chunk * nRanks; i++){
  //     h_input[i] = (float)i;
  // }

  __nv_bfloat16 *host_list = (__nv_bfloat16*)malloc(elems_per_chunk * nRanks * sizeof(__nv_bfloat16));
  __nv_bfloat16 *host_input = (__nv_bfloat16*)malloc(elems_per_chunk * nRanks * sizeof(__nv_bfloat16));
  __nv_bfloat16 *output = (__nv_bfloat16*)malloc(elems_per_chunk * nRanks * sizeof(__nv_bfloat16));

  for(int i = 0; i < elems_per_chunk * nRanks; i++){
    host_list[i] = (__nv_bfloat16)i;
    host_input[i] = (__nv_bfloat16)(i * 2);
  }

  __nv_bfloat16* device_input;
  __nv_bfloat16* device_list;
  __nv_bfloat16* device_output;
  int8_t* device_quant;
  
  const int param_size = 2 * sizeof(float);

  cudaMallocAsync((void**)&device_input, nRanks * elems_per_chunk * sizeof(__nv_bfloat16), stream);
  cudaMallocAsync((void**)&device_list, nRanks * elems_per_chunk * sizeof(__nv_bfloat16), stream);
  cudaMallocAsync((void**)&device_quant, nRanks * (elems_per_chunk_padding * 2 * sizeof(int8_t) + groups_per_chunk_padding * param_size * sizeof(float)), stream);
  cudaMallocAsync((void**)&device_output, nRanks * elems_per_chunk * sizeof(__nv_bfloat16), stream);

  const int num_bits = 8;

  cudaMemcpyAsync((void*)device_input, host_input, nRanks * elems_per_chunk * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync((void*)device_list, host_list, nRanks * elems_per_chunk * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream);
  for (int rank = 0; rank < nRanks; rank++){
    // launch_fused_sub_cuda((__nv_bfloat16*)device_output, (__nv_bfloat16*)device_input + rank * elems_per_rank, (__nv_bfloat16*)device_list, groups_per_rank, elems_per_group, nRanks, rank * elems_per_rank, stream);
    launch_fused_sub_quant_cuda((int8_t*)(device_quant + rank * (elems_per_chunk_padding / (8/num_bits) + groups_per_chunk_padding * param_size)), 
            (__nv_bfloat16*)device_list, (__nv_bfloat16*)device_input + rank * elems_per_chunk, num_bits, quantize::Type::Symmetric,
            elems_per_group, elems_per_chunk, nRanks, rank, stream);
  }
  __nv_bfloat16* device_sub;
  cudaMallocAsync((void**)&device_sub, nRanks * elems_per_chunk * sizeof(__nv_bfloat16), stream);

  launch_dequantize_kernel(device_sub, device_quant, nullptr, quantize::Type::Symmetric, num_bits, 
          elems_per_group, elems_per_chunk, nRanks * elems_per_chunk, stream);
  
  __nv_bfloat16* sub_output=(__nv_bfloat16*)malloc(nRanks * elems_per_chunk * sizeof(__nv_bfloat16));

  cudaMemcpyAsync((void*)sub_output, device_sub, nRanks * elems_per_chunk * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream);

  launch_fused_dequant_add_cuda((__nv_bfloat16*)device_output, (__nv_bfloat16*)device_list, (int8_t *)device_quant, num_bits, quantize::Type::Symmetric,
        elems_per_group, elems_per_chunk, nRanks, stream);

  __nv_bfloat16* add_output=(__nv_bfloat16*)malloc(nRanks * elems_per_chunk * sizeof(__nv_bfloat16));
  
  cudaMemcpyAsync((void*)add_output, device_output, nRanks * elems_per_chunk * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream);

  cudaStreamSynchronize(stream);
  CUDACHECK(cudaGetLastError());
  for(int rank = 0; rank < nRanks ; rank++ ){
    for(int i=0;i<elems_per_chunk; i++ ){
      printf("org %f list %f sub %f add %f\n", __bfloat162float(host_input[rank * elems_per_chunk + i]), __bfloat162float(host_list[rank * elems_per_chunk + i]), 
                 __bfloat162float(sub_output[rank * elems_per_chunk + i]), __bfloat162float(add_output[rank * elems_per_chunk + i]));
    }
    printf("rankId %d: \n", rank);
  }
}
  