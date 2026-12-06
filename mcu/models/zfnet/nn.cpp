#include "nn.h"
#include "arm_math.h"
#include "dsp/matrix_functions.h"

#define CONV2_DR

static uint8_t mean[DATA_OUT_CH*DATA_OUT_DIM*DATA_OUT_DIM] = MEAN_DATA;

static q7_t conv1_wt[CONV1_IN_CH*CONV1_KER_DIM*CONV1_KER_DIM*CONV1_OUT_CH] = {0};
static q7_t conv1_bias[CONV1_OUT_CH] = {0};
static q7_t proj_bias[LSH_H] = {0};

static q7_t conv2_wt[CONV2_IN_CH*CONV2_KER_DIM*CONV2_KER_DIM*CONV2_OUT_CH] = {0};
static q7_t conv2_bias[CONV2_OUT_CH] = {0};

static q7_t ip1_wt[IP1_IN_DIM*IP1_OUT_DIM] = {0};
static q7_t ip1_bias[IP1_OUT_DIM] = {0};

q7_t col_buffer[6400];
q7_t scratch_buffer[81000];

void mean_subtract(q7_t* image_data) {
  for(int i=0; i<DATA_OUT_CH*DATA_OUT_DIM*DATA_OUT_DIM; i++) { int x = image_data[i]; }
  printf("image data!!\n");
  for(int i=0; i<DATA_OUT_CH*DATA_OUT_DIM*DATA_OUT_DIM; i++) { int x = mean[i]; }
  printf("mean data!!\n");

  for(int i=0; i<DATA_OUT_CH*DATA_OUT_DIM*DATA_OUT_DIM; i++) {
    image_data[i] = (q7_t)__SSAT( ((int)(image_data[i] - mean[i]) >> DATA_RSHIFT), 8);
  }
    printf("done\n");
}

float32_t run_nn(q7_t* input_data, q7_t* output_data, q7_t* LSH_wt, uint8_t options) {

  int trec[4] = {0, 1, 0, 0};

  using namespace std::chrono;
  Timer t;
  t.start();
  q7_t* buffer1 = scratch_buffer;
  q7_t* buffer2 = buffer1;
  printf("@@@@@@\n");
  mean_subtract(input_data);

  uint32_t cmsis_nn_prog_s = us_ticker_read();
  uint16_t Round = 512;
  printf("@@@@@@\n");
  for (int i = 0; i < Round; i++){
    buffer1 = arm_nn_mat_mult_kernel_q7_q15(
        LSH_wt, (q15_t*)col_buffer, LSH_H, LSH_L, 0, 0,proj_bias, buffer1);
  }
  printf("@@@@@@\n");
  uint32_t cmsis_nn_prog_e = us_ticker_read();
  float cmsis_nn_prog_d = (float)(cmsis_nn_prog_e-cmsis_nn_prog_s)/1000;

  t.start();
  // CONV1
  if (trec[1])
   arm_convolve_HWC_q7_RGB_cluster(input_data, CONV1_IN_DIM, CONV1_IN_CH, conv1_wt, CONV1_OUT_CH, CONV1_KER_DIM, CONV1_PAD, CONV1_STRIDE, conv1_bias, CONV1_BIAS_LSHIFT, CONV1_OUT_RSHIFT, buffer1, CONV1_OUT_DIM, LSH_wt, LSH_L, LSH_H);
  else
   arm_convolve_HWC_q7_basic(input_data, CONV1_IN_DIM, CONV1_IN_CH, conv1_wt, CONV1_OUT_CH, CONV1_KER_DIM, CONV1_PAD, CONV1_STRIDE, conv1_bias, CONV1_BIAS_LSHIFT, CONV1_OUT_RSHIFT, buffer1, CONV1_OUT_DIM, (q15_t*)col_buffer, NULL);
   arm_relu_q7(buffer1, RELU1_OUT_DIM*RELU1_OUT_DIM*RELU1_OUT_CH);
   arm_maxpool_q7_HWC(buffer1, POOL1_IN_DIM, POOL1_IN_CH, POOL1_KER_DIM, POOL1_PAD, POOL1_STRIDE, POOL1_OUT_DIM, col_buffer, buffer2);

  if (trec[2])
    arm_convolve_HWC_q7_RGB_cluster(buffer2, CONV2_IN_DIM, CONV2_IN_CH, conv2_wt, CONV2_OUT_CH, CONV2_KER_DIM, CONV2_PAD, CONV2_STRIDE, conv2_bias, CONV2_BIAS_LSHIFT, CONV2_OUT_RSHIFT, buffer1, CONV2_OUT_DIM, LSH_wt, LSH_L, LSH_H);
  else
   arm_convolve_HWC_q7_basic(buffer2, CONV2_IN_DIM, CONV2_IN_CH, conv2_wt, CONV2_OUT_CH, CONV2_KER_DIM, CONV2_PAD, CONV2_STRIDE, conv2_bias, CONV2_BIAS_LSHIFT, CONV2_OUT_RSHIFT, buffer1, CONV2_OUT_DIM, (q15_t*)col_buffer, NULL);
   arm_relu_q7(buffer1, RELU2_OUT_DIM*RELU2_OUT_DIM*RELU2_OUT_CH);
   arm_avepool_q7_HWC(buffer1, POOL2_IN_DIM, POOL2_IN_CH, POOL2_KER_DIM, POOL2_PAD, POOL2_STRIDE, POOL2_OUT_DIM, col_buffer, buffer2);

  // CONV3
  if (trec[3])
    arm_convolve_HWC_q7_RGB_cluster(buffer2, CONV3_IN_DIM, CONV3_IN_CH, conv2_wt, CONV3_OUT_CH, CONV3_KER_DIM, CONV3_PAD, CONV3_STRIDE, conv2_bias, CONV3_BIAS_LSHIFT, CONV3_OUT_RSHIFT, buffer1, CONV3_OUT_DIM, LSH_wt, LSH_L, LSH_H);
  else
   arm_convolve_HWC_q7_basic(buffer2, CONV3_IN_DIM, CONV3_IN_CH, conv2_wt, CONV3_OUT_CH, CONV3_KER_DIM, CONV3_PAD, CONV3_STRIDE, conv2_bias, CONV3_BIAS_LSHIFT, CONV3_OUT_RSHIFT, buffer1, CONV3_OUT_DIM, (q15_t*)col_buffer, NULL);
   arm_relu_q7(buffer1, RELU3_OUT_DIM*RELU3_OUT_DIM*RELU3_OUT_CH);

  // CONV4
   arm_convolve_HWC_q7_basic(buffer1, CONV4_IN_DIM, CONV4_IN_CH, conv2_wt, CONV4_OUT_CH, CONV4_KER_DIM, CONV4_PAD, CONV4_STRIDE, conv2_bias, CONV4_BIAS_LSHIFT, CONV4_OUT_RSHIFT, buffer2, CONV4_OUT_DIM, (q15_t*)col_buffer, NULL);
   arm_relu_q7(buffer2, RELU4_OUT_DIM*RELU4_OUT_DIM*RELU4_OUT_CH);

  // CONV5
   arm_convolve_HWC_q7_basic(buffer2, CONV5_IN_DIM, CONV5_IN_CH, conv2_wt, CONV5_OUT_CH, CONV5_KER_DIM, CONV5_PAD, CONV5_STRIDE, conv2_bias, CONV5_BIAS_LSHIFT, CONV5_OUT_RSHIFT, buffer1, CONV5_OUT_DIM, (q15_t*)col_buffer, NULL);
   arm_relu_q7(buffer1, RELU5_OUT_DIM*RELU5_OUT_DIM*RELU5_OUT_CH);
   arm_avepool_q7_HWC(buffer1, POOL5_IN_DIM, POOL5_IN_CH, POOL5_KER_DIM, POOL5_PAD, POOL5_STRIDE, POOL5_OUT_DIM, col_buffer, buffer2);

  arm_fully_connected_q7_opt(buffer2, ip1_wt, IP1_IN_DIM, IP1_OUT_DIM, IP1_BIAS_LSHIFT, IP1_OUT_RSHIFT, ip1_bias, buffer1, (q15_t*)col_buffer);
  arm_relu_q7(buffer1, IP1_OUT_DIM*IP1_OUT_DIM);

  arm_fully_connected_q7_opt(buffer1, ip1_wt, IP2_IN_DIM, IP2_OUT_DIM, IP1_BIAS_LSHIFT, IP1_OUT_RSHIFT, ip1_bias, buffer2, (q15_t*)col_buffer);
  arm_relu_q7(buffer2, IP2_OUT_DIM*IP2_OUT_DIM);

  arm_fully_connected_q7_opt(buffer2, ip1_wt, IP3_IN_DIM, IP3_OUT_DIM, IP1_BIAS_LSHIFT, IP1_OUT_RSHIFT, ip1_bias, output_data, (q15_t*)col_buffer);

  t.stop();
  printf("Total recorded time (ms): %.2f\n", duration<float>{t.elapsed_time()}.count()*1000.0);
  fflush( stdout );
  return duration<float>{t.elapsed_time()}.count()*1000.0;
}
