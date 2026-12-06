#include "nn.h"
#include "arm_math.h"
#include "dsp/matrix_functions.h"

const uint8_t mean[DATA_OUT_CH*DATA_OUT_DIM*DATA_OUT_DIM] = MEAN_DATA;

const q7_t conv1_wt_old[3*5*5*32] = CONV1_WT;
static q7_t conv1_wt[3*3*3*CONV1_OUT_CH];
const q7_t conv1_bias_old[32] = CONV1_BIAS;
static q7_t conv1_bias[CONV1_OUT_CH];
q7_t proj_bias[LSH_H] = {0};

const q7_t conv2_wt[96*16]=CONV2_WT1;
const q7_t conv2_bias[CONV1_OUT_CH]={0};
const q7_t conv2_pw_wt[CONV2_OUT_CH*CONV1_OUT_CH]=CONV2_WT2;
const q7_t conv2_pw_bias[CONV2_OUT_CH]=CONV2_BIAS;
const q7_t conv3_ds_wt[CONV2_OUT_CH*CONV3_DS_KX*CONV3_DS_KY]=CONV3_WT1;
const q7_t conv3_ds_bias[CONV2_OUT_CH]=CONV2_BIAS;
const q7_t conv3_pw_wt[CONV3_OUT_CH*CONV2_OUT_CH]=CONV3_WT2;
const q7_t conv3_pw_bias[CONV3_OUT_CH]=CONV2_BIAS;
const q7_t conv4_ds_wt[CONV3_OUT_CH*CONV4_DS_KX*CONV4_DS_KY]=CONV4_WT1;
const q7_t conv4_ds_bias[CONV3_OUT_CH]=CONV2_BIAS;
const q7_t conv4_pw_wt[CONV4_OUT_CH*CONV3_OUT_CH]=CONV4_WT2;
const q7_t conv4_pw_bias[CONV4_OUT_CH]=CONV2_BIAS;
const q7_t conv5_ds_wt[CONV4_OUT_CH*CONV5_DS_KX*CONV5_DS_KY]=CONV5_WT1;
const q7_t conv5_ds_bias[CONV4_OUT_CH]=CONV2_BIAS;
const q7_t conv5_pw_wt[CONV5_OUT_CH*CONV4_OUT_CH]=CONV5_WT2;
const q7_t conv5_pw_bias[CONV5_OUT_CH]=CONV2_BIAS;
const q7_t final_fc_wt[CONV5_OUT_CH*OUT_DIM]=CONV5_WT1;
const q7_t final_fc_bias[OUT_DIM]={0};

q7_t col_buffer[6400];
q7_t scratch_buffer[32*32*32*4];

void mean_subtract(q7_t* image_data) {
  for(int i=0; i<DATA_OUT_CH*DATA_OUT_DIM*DATA_OUT_DIM; i++) {
    image_data[i] = (q7_t)__SSAT( ((int)(image_data[i] - mean[i]) >> DATA_RSHIFT), 8);
  }
}

uint32_t data[5] = {0, 1, 2, 3, 4};
uint32_t Rx_data[600]; // 3*5*5*32

float32_t run_nn(q7_t* input_data, q7_t* output_data, q7_t* LSH_wt, uint8_t options) {
  using namespace std::chrono;
  //              0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10
  int trec[11] = {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0};

  Timer t;
  q7_t* buffer1 = scratch_buffer;
  q7_t* buffer2 = buffer1 + 32768;
  q7_t* buffer3 = buffer2 + 65536;

  arm_convolve_HWC_q7_RGB(input_data, CONV1_IN_DIM, CONV1_IN_CH, conv1_wt, CONV1_OUT_CH, CONV1_KER_DIM, CONV1_PAD, CONV1_STRIDE, conv1_bias, CONV1_BIAS_LSHIFT, CONV1_OUT_RSHIFT, buffer1, CONV1_OUT_DIM, (q15_t*)col_buffer, NULL);

  arm_relu_q7(buffer1,CONV1_OUT_DIM*CONV1_OUT_DIM*CONV1_OUT_CH);

    //CONV2 : 1x1 squeeze + 1x1 expand + 3x3 expand conv

  //1x1 squeeze
  arm_convolve_HWC_q7_basic(buffer1, CONV2_IN_DIM, CONV2_IN_CH, conv2_wt, CONV2_OUT_S_CH, 1, 0, 1, conv2_bias, CONV2_BIAS_LSHIFT, 5, buffer2, CONV2_OUT_X, (q15_t*)col_buffer, NULL);

  //1x1 expand
  arm_convolve_HWC_q7_basic(buffer2, CONV2_IN_DIM, CONV2_IN_CH, conv2_wt, CONV2_OUT_CH, 1, 0, 1, conv2_bias, CONV2_BIAS_LSHIFT, CONV2_OUT_RSHIFT, buffer3, CONV2_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer3,CONV2_OUT_X*CONV2_OUT_X*CONV2_OUT_E_CH);

  //3x3 expand
  if (trec[2])
    arm_convolve_HWC_q7_RGB_cluster(buffer2, CONV2_IN_DIM, CONV2_IN_CH, conv2_wt, CONV2_OUT_E_CH, 3, 1, 1, conv2_bias, CONV2_BIAS_LSHIFT, CONV2_OUT_RSHIFT, buffer1, CONV2_OUT_X, LSH_wt, LSH_L, LSH_H);
  else
    arm_convolve_HWC_q7_basic(buffer2, CONV2_IN_DIM, CONV2_IN_CH, conv2_wt, CONV2_OUT_E_CH, 3, 1, 1, conv2_bias, CONV2_BIAS_LSHIFT, CONV2_OUT_RSHIFT, buffer1, CONV2_OUT_X, (q15_t*)col_buffer, NULL);

  // bypass conv1x1
  arm_convolve_HWC_q7_basic(buffer2, CONV2_IN_DIM, CONV2_IN_CH, conv2_wt, CONV2_OUT_CH, 1, 0, 1, conv2_bias, CONV2_BIAS_LSHIFT, CONV2_OUT_RSHIFT, buffer3, CONV2_OUT_X, (q15_t*)col_buffer, NULL);

  arm_relu_q7(buffer2,CONV2_OUT_X*CONV2_OUT_X*CONV2_OUT_E_CH);

  for (int i = 0; i < 2; i ++)
    arm_concatenation_s8_z(buffer2, CONV2_IN_X, CONV2_IN_Y, CONV2_OUT_S_CH, 1, buffer1, CONV2_OUT_CH, i * CONV2_OUT_E_CH);

  arm_elementwise_add_s8(buffer1, buffer3, 0,0,0,0,0,0,0, buffer3, 0,0,0, -127, 128, 32768);

    //CONV3 : 1x1 squeeze + 1x1 expand + 3x3 expand conv

  //1x1 squeeze
  arm_convolve_HWC_q7_basic(buffer3, CONV3_IN_DIM, CONV3_IN_CH, conv2_wt, CONV3_OUT_S_CH, 1, 0, 1, conv2_bias, CONV3_BIAS_LSHIFT, 9, buffer2, CONV3_OUT_X, (q15_t*)col_buffer, NULL);

  arm_relu_q7(buffer2,CONV3_OUT_X*CONV3_OUT_X*CONV3_OUT_S_CH);

  //1x1 expand
  arm_convolve_HWC_q7_basic(buffer2, CONV3_IN_DIM, CONV3_IN_CH, conv2_wt, CONV3_OUT_E_CH, 1, 0, 1, conv2_bias, CONV3_BIAS_LSHIFT, CONV3_OUT_RSHIFT, buffer1, CONV3_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV3_OUT_X*CONV3_OUT_X*CONV3_OUT_E_CH);

  //3x3 expand
  if (trec[3])
    arm_convolve_HWC_q7_RGB_cluster(buffer2, CONV3_IN_DIM, CONV3_IN_CH, conv2_wt, CONV3_OUT_E_CH, 3, 1, 1, conv2_bias, CONV3_BIAS_LSHIFT, CONV3_OUT_RSHIFT, buffer1, CONV3_OUT_X, LSH_wt, LSH_L, LSH_H);
  else
    arm_convolve_HWC_q7_basic(buffer2, CONV3_IN_DIM, CONV3_IN_CH, conv2_wt, CONV3_OUT_E_CH, 3, 1, 1, conv2_bias, CONV3_BIAS_LSHIFT, CONV3_OUT_RSHIFT, buffer1, CONV3_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV3_OUT_X*CONV3_OUT_X*CONV3_OUT_E_CH);

  for (int i = 0; i < 2; i ++)
    arm_concatenation_s8_z(buffer1, CONV3_IN_X, CONV3_IN_Y, CONV3_OUT_S_CH, 1, buffer2, CONV3_OUT_CH, i * CONV3_OUT_E_CH);

  arm_elementwise_add_s8(buffer1, buffer3, 0,0,0,0,0,0,0, buffer2, 0,0,0, -127, 128, 32768);

  for (int i = 0 ; i < 8 * 8 * 24; i ++)
    buffer2[i] = rand() % 128;

  //CONV4 : 1x1 squeeze + 1x1 expand + 3x3 expand conv

  //1x1 squeeze
  arm_convolve_HWC_q7_basic(buffer2, CONV3_OUT_X, CONV3_OUT_CH, conv2_wt, CONV4_OUT_S_CH, 1, 0, 2, conv2_bias, CONV2_BIAS_LSHIFT, 9, buffer1, CONV4_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV4_OUT_X*CONV4_OUT_X*CONV4_OUT_S_CH);

  //1x1 expand
  arm_convolve_HWC_q7_basic(buffer1, CONV4_IN_DIM, CONV4_IN_CH, conv2_wt, CONV4_OUT_E_CH, 1, 0, 1, conv2_bias, CONV2_BIAS_LSHIFT, CONV2_OUT_RSHIFT, buffer2, CONV4_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2,CONV4_OUT_X*CONV4_OUT_X*CONV4_OUT_E_CH);

  //3x3 expand
  if (trec[4])
    arm_convolve_HWC_q7_RGB_cluster(buffer1, CONV4_IN_DIM, CONV4_IN_CH, conv2_wt, CONV4_OUT_E_CH, 3, 1, 1, conv2_bias, CONV2_BIAS_LSHIFT, CONV2_OUT_RSHIFT, buffer1, CONV2_OUT_X, LSH_wt, LSH_L, LSH_H);
  else
    arm_convolve_HWC_q7_basic(buffer1, CONV4_IN_DIM, CONV4_IN_CH, conv2_wt, CONV4_OUT_E_CH, 3, 1, 1, conv2_bias, CONV2_BIAS_LSHIFT, CONV2_OUT_RSHIFT, buffer2, CONV4_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2,CONV5_OUT_X*CONV5_OUT_X*CONV5_OUT_E_CH);

  // bypass2 conv 1x1
  arm_convolve_HWC_q7_basic(buffer2, CONV3_OUT_X, CONV3_OUT_CH, conv2_wt, CONV4_OUT_CH, 1, 0, 1, conv2_bias, CONV2_BIAS_LSHIFT, CONV2_OUT_RSHIFT, buffer3, CONV4_OUT_X, (q15_t*)col_buffer, NULL);

  for (int i = 0; i < 2; i ++)
    arm_concatenation_s8_z(buffer2, CONV4_IN_X, CONV4_IN_Y, CONV4_OUT_S_CH, 1, buffer1, CONV4_OUT_CH, i * CONV4_OUT_E_CH);

  arm_elementwise_add_s8(buffer1, buffer3, 0,0,0,0,0,0,0, buffer2, 0,0,0, -127, 128, 32768);

  //CONV5 : 1x1 squeeze + 1x1 expand + 3x3 expand conv

  //1x1 squeeze
  arm_convolve_HWC_q7_basic(buffer3, CONV5_IN_DIM, CONV5_IN_CH, conv2_wt, CONV5_OUT_S_CH, 1, 0, 1, conv2_bias, CONV2_BIAS_LSHIFT, CONV5_OUT_RSHIFT, buffer2, CONV5_OUT_X, (q15_t*)col_buffer, NULL);

  arm_relu_q7(buffer2,CONV5_OUT_X*CONV5_OUT_X*CONV5_OUT_S_CH);

  //1x1 expand
  arm_convolve_HWC_q7_basic(buffer2, CONV5_IN_DIM, CONV5_IN_CH, conv2_wt, CONV5_OUT_E_CH, 1, 0, 1, conv2_bias, CONV2_BIAS_LSHIFT, CONV5_OUT_RSHIFT, buffer1, CONV5_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV5_OUT_X*CONV5_OUT_X*CONV5_OUT_E_CH);

  //3x3 expand
  if (trec[5])
    arm_convolve_HWC_q7_RGB_cluster(buffer2, CONV5_IN_DIM, CONV5_IN_CH, conv2_wt, CONV5_OUT_E_CH, 3, 1, 1, conv2_bias, CONV2_BIAS_LSHIFT, CONV2_OUT_RSHIFT, buffer1, CONV5_OUT_X, LSH_wt, LSH_L, LSH_H);
  else
    arm_convolve_HWC_q7_basic(buffer2, CONV5_IN_DIM, CONV5_IN_CH, conv2_wt, CONV5_OUT_E_CH, 3, 1, 1, conv2_bias, CONV2_BIAS_LSHIFT, CONV5_OUT_RSHIFT, buffer1, CONV5_OUT_X, (q15_t*)col_buffer, NULL);

  arm_relu_q7(buffer1,CONV5_OUT_X*CONV5_OUT_X*CONV5_OUT_E_CH);

  for (int i = 0; i < 2; i ++)
    arm_concatenation_s8_z(buffer1, CONV5_IN_X, CONV5_IN_Y, CONV5_OUT_S_CH, 1, buffer2, CONV5_OUT_CH, i * CONV5_OUT_E_CH);

  arm_elementwise_add_s8(buffer2, buffer1, 0,0,0,0,0,0,0, buffer3, 0,0,0, -127, 128, 32768);

  //CONV6 : 1x1 squeeze + 1x1 expand + 3x3 expand conv

  for (int i = 0; i < CONV6_IN_DIM * CONV6_IN_DIM * CONV6_IN_CH; i += 2)
    buffer3[i] = rand() % 128;

  //1x1 squeeze
  arm_convolve_HWC_q7_basic(buffer3, CONV6_IN_DIM, CONV6_IN_CH, conv2_wt, CONV6_OUT_S_CH, 1, 0, 1, conv2_bias, CONV2_BIAS_LSHIFT, CONV6_OUT_RSHIFT, buffer2, CONV6_OUT_X, (q15_t*)col_buffer, NULL);

  arm_relu_q7(buffer2,CONV6_OUT_X*CONV6_OUT_X*CONV6_OUT_S_CH);

  //1x1 expand
  arm_convolve_HWC_q7_basic(buffer2, CONV6_IN_DIM, CONV6_IN_CH, conv2_wt, CONV6_OUT_E_CH, 1, 0, 1, conv2_bias, CONV2_BIAS_LSHIFT, CONV6_OUT_RSHIFT, buffer1, CONV6_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV6_OUT_X*CONV6_OUT_X*CONV6_OUT_E_CH);

  //3x3 expand
  if (trec[6])
    arm_convolve_HWC_q7_RGB_cluster(buffer2, CONV6_IN_DIM, CONV6_IN_CH, conv2_wt, CONV6_OUT_E_CH, 3, 1, 1, conv2_bias, CONV6_BIAS_LSHIFT, CONV6_OUT_RSHIFT, buffer1, CONV6_OUT_X, LSH_wt, LSH_L, LSH_H);
  else
    arm_convolve_HWC_q7_basic(buffer2, CONV6_IN_DIM, CONV6_IN_CH, conv2_wt, CONV6_OUT_E_CH, 3, 1, 1, conv2_bias, CONV6_BIAS_LSHIFT, CONV6_OUT_RSHIFT, buffer1, CONV6_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV6_OUT_X*CONV6_OUT_X*CONV6_OUT_E_CH);

  for (int i = 0; i < 2; i ++)
    arm_concatenation_s8_z(buffer1, CONV6_IN_X, CONV6_IN_Y, CONV6_OUT_S_CH, 1, buffer2, CONV6_OUT_CH, i * CONV6_OUT_E_CH);

  arm_elementwise_add_s8(buffer2, buffer3, 0,0,0,0,0,0,0, buffer1, 0,0,0, -127, 128, 32768);

  //CONV7 : 1x1 squeeze + 1x1 expand + 3x3 expand conv

  //1x1 squeeze
  arm_convolve_HWC_q7_basic(buffer3, CONV7_IN_DIM, CONV7_IN_CH, conv2_wt, CONV7_OUT_S_CH, 1, 0, 1, conv2_bias, CONV7_BIAS_LSHIFT, CONV7_OUT_RSHIFT, buffer2, CONV7_OUT_X, (q15_t*)col_buffer, NULL);

  arm_relu_q7(buffer2,CONV7_OUT_X*CONV7_OUT_X*CONV7_OUT_S_CH);

  //1x1 expand
  arm_convolve_HWC_q7_basic(buffer2, CONV7_IN_DIM, CONV7_IN_CH, conv2_wt, CONV7_OUT_E_CH, 1, 0, 1, conv2_bias, CONV7_BIAS_LSHIFT, CONV7_OUT_RSHIFT, buffer1, CONV7_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV7_OUT_X*CONV7_OUT_X*CONV7_OUT_E_CH);

  //3x3 expand
  if (trec[7])
    arm_convolve_HWC_q7_RGB_cluster(buffer2, CONV7_IN_DIM, CONV7_IN_CH, conv2_wt, CONV7_OUT_E_CH, 3, 1, 1, conv2_bias, CONV7_BIAS_LSHIFT, CONV7_OUT_RSHIFT, buffer1, CONV7_OUT_X, LSH_wt, LSH_L, LSH_H);
  else
    arm_convolve_HWC_q7_basic(buffer2, CONV7_IN_DIM, CONV7_IN_CH, conv2_wt, CONV7_OUT_E_CH, 3, 1, 1, conv2_bias, CONV7_BIAS_LSHIFT, CONV7_OUT_RSHIFT, buffer1, CONV7_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV7_OUT_X*CONV7_OUT_X*CONV7_OUT_E_CH);

  for (int i = 0; i < 2; i ++)
    arm_concatenation_s8_z(buffer1, CONV7_IN_X, CONV7_IN_Y, CONV7_OUT_S_CH, 1, buffer2, CONV7_OUT_CH, i * CONV7_OUT_E_CH);

  arm_elementwise_add_s8(buffer2, buffer3, 0,0,0,0,0,0,0, buffer1, 0,0,0, -127, 128, 32768);

  return 0;
}