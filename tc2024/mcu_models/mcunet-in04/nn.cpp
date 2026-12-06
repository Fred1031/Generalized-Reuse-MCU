#include "nn.h"
#include "arm_math.h"
#include "dsp/matrix_functions.h"

static uint8_t mean[DATA_OUT_CH*DATA_OUT_DIM*DATA_OUT_DIM] = MEAN_DATA;

static q7_t conv1_wt_old[3*5*5*32] = CONV1_WT;
static q7_t conv1_wt[3*3*3*CONV1_OUT_CH];
static q7_t conv1_bias_old[32] = CONV1_BIAS;
static q7_t conv1_bias[CONV1_OUT_CH];
static q7_t proj_bias[LSH_H] = {0};

#define SINGLE_LAYER
#ifndef SINGLE_LAYER
static q7_t conv2_wt[32*5*5*32] = CONV2_WT;
static q7_t conv2_bias[32] = CONV2_BIAS;

static q7_t conv3_wt[CONV3_IN_CH*CONV3_KER_DIM*CONV3_KER_DIM*CONV3_OUT_CH] = CONV3_WT;
static q7_t conv3_bias[CONV3_OUT_CH] = CONV3_BIAS;

static q7_t ip1_wt[1024*10] = IP1_WT;
static q7_t ip1_bias[IP1_OUT_DIM] = IP1_BIAS;
#endif

const q7_t conv2_ds_wt[CONV1_OUT_CH*CONV2_DS_KX*CONV2_DS_KY]=CONV2_WT1;
const q7_t conv2_ds_bias[CONV1_OUT_CH]={0};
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
const q7_t final_fc_wt[320*1000]=CONV5_WT1;
const q7_t final_fc_bias[OUT_DIM]={0};

q7_t col_buffer[6400 * 10];
q7_t scratch_buffer[32*32*32*3];

void mean_subtract(q7_t* image_data) {
  for(int i=0; i<DATA_OUT_CH*DATA_OUT_DIM*DATA_OUT_DIM; i++) {
    image_data[i] = (q7_t)__SSAT( ((int)(image_data[i] - mean[i]) >> DATA_RSHIFT), 8);
  }
}

uint32_t data[5] = {0, 1, 2, 3, 4};
uint32_t Rx_data[600]; // 3*5*5*32

float32_t run_nn(q7_t* input_data, q7_t* output_data, q7_t* LSH_wt, uint8_t options) {
  using namespace std::chrono;

  Timer t;
  q7_t* buffer1 = scratch_buffer;
  q7_t* buffer2 = buffer1 + 32768;

#ifdef DEBUG_ON
  for (int j = 0; j < 3; j ++, puts(""))
    for (int i = 0; i < 3 * 32; i ++)
      printf("%hhd ", input_data[j * 3 * 32 + i]); puts("");
#endif
  for (int i = 0; i < 3*3*3*CONV1_OUT_CH; i ++)
    conv1_wt[i] = conv1_wt_old[i % (3*3*3*CONV1_OUT_CH)];

    for (int i = 32*32*3; i < 64*64*3; i ++)
      input_data[i] = input_data[i % (32*32*3)];

    t.start();

    arm_convolve_HWC_q7_RGB(input_data, 64, 3, conv1_wt, 32, 3, 1, 2, conv1_bias, CONV1_BIAS_LSHIFT, CONV1_OUT_RSHIFT, buffer1, 32, (q15_t*)col_buffer, NULL);

  arm_relu_q7(buffer1,CONV1_OUT_DIM*CONV1_OUT_DIM*CONV1_OUT_CH);

  //CONV0 : DS + PW conv
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_depthwise_separable_conv_HWC_q7_nonsquare(buffer1, 32, 32, 32, conv2_ds_wt, 32, 3, 3, 1, 1, 1, 1, conv2_ds_bias, CONV2_DS_BIAS_LSHIFT,CONV2_DS_OUT_RSHIFT,buffer2, 32, 32,(q15_t*)col_buffer, NULL);

  arm_relu_q7(buffer2, 32*32*32);

  arm_convolve_HWC_q7_basic(buffer2, 32, 32, conv2_pw_wt, 16, 1, 0, 1, conv2_pw_bias, CONV2_PW_BIAS_LSHIFT, CONV2_PW_OUT_RSHIFT, buffer1, 32, (q15_t*)col_buffer, NULL);

  arm_relu_q7(buffer1, 32*32*16);

  /*fully connected*/

  //CONV1 : DS + PW conv
  arm_convolve_HWC_q7_basic(buffer2, 32, 16, conv4_pw_wt, 48, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 32, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 32*32*48);
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_depthwise_separable_conv_HWC_q7_nonsquare(buffer1, 32, 32, 48, conv2_ds_wt, 48, 7, 7, 3, 3, 2, 2, conv2_ds_bias, CONV2_DS_BIAS_LSHIFT,CONV2_DS_OUT_RSHIFT,buffer2, 16, 16,(q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 16*16*48);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, 16, 48, conv4_pw_wt, 24, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 16, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1, 16*16*24);

  //CONV2 : DS + PW conv
  arm_convolve_HWC_q7_basic(buffer2, 16, 24, conv4_pw_wt, 120, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 16, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 16*16*120);
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_depthwise_separable_conv_HWC_q7_nonsquare(buffer1, 16, 16, 120, conv2_ds_wt, 120, 3, 3, 1, 1, 1, 1, conv2_ds_bias, CONV2_DS_BIAS_LSHIFT,CONV2_DS_OUT_RSHIFT,buffer2, 16, 16,(q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 16*16*120);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, 16, 120, conv4_pw_wt, 24, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 16, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1, 16*16*24);

  //CONV3 : DS + PW conv

  //mobile_inverted_conv
  t.start();
  arm_convolve_HWC_q7_basic(buffer1, 16, 24, conv3_pw_wt, 96, 1, 0, 1, conv3_pw_wt, CONV2_BIAS_LSHIFT, CONV2_OUT_RSHIFT, buffer1, 16, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 16*16*96);

  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_depthwise_separable_conv_HWC_q7_nonsquare(buffer1, 16, 16, 96,conv3_ds_wt, 96, 5, 5, 3, 3, 1, 1,conv3_ds_bias,CONV3_DS_BIAS_LSHIFT,CONV3_DS_OUT_RSHIFT,buffer2, 16, 16,(q15_t*)col_buffer, NULL);

  arm_relu_q7(buffer2, 16*16*96);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, 16, 96, conv3_pw_wt, 24, 1, 0, 1, conv3_pw_bias, CONV3_PW_BIAS_LSHIFT, CONV3_PW_OUT_RSHIFT, buffer1, 16, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1, 16*16*24);

  //CONV4 : DS + PW conv
  arm_convolve_HWC_q7_basic(buffer2, 16, 24, conv4_pw_wt, 120, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 16, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, CONV4_OUT_X*CONV4_OUT_Y*CONV3_OUT_CH);
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_depthwise_separable_conv_HWC_q7_nonsquare(buffer1, 16, 16, 120, conv2_ds_wt, 120, 7, 7, 3, 3, 2, 2, conv2_ds_bias, CONV2_DS_BIAS_LSHIFT,CONV2_DS_OUT_RSHIFT,buffer2, 8, 8,(q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 8*8*120);
   for (int i = 0; i < 8*8*120; i ++) {
      buffer2[i] = rand() % 128;
   }
  arm_convolve_HWC_q7_basic(buffer2, 8, 120, conv4_pw_wt, 40, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 8, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1, 8*8*40);
  for (int i = 0; i < 8*8*40; i ++) {
      buffer1[i] = rand() % 128;
   }

  //CONV5 : DS + PW conv
  arm_convolve_HWC_q7_basic(buffer2, 8, 40, conv4_pw_wt, 160, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 8, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 8*8*160);
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_depthwise_separable_conv_HWC_q7_nonsquare(buffer1, 8, 8, 160, conv2_ds_wt, 160, 3, 3, 1, 1, 1, 1, conv2_ds_bias, CONV2_DS_BIAS_LSHIFT,CONV2_DS_OUT_RSHIFT,buffer2, 8, 8,(q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 8*8*160);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, 8, 160, conv4_pw_wt, 40, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 8, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1, 8*8*40);

  //CONV6 : DS + PW conv
  arm_convolve_HWC_q7_basic(buffer2, 8, 40, conv4_pw_wt, 160, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 8, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 8*8*160);
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_depthwise_separable_conv_HWC_q7_nonsquare(buffer1, 8, 8, 160, conv2_ds_wt, 160, 7, 7, 3, 3, 1, 1, conv2_ds_bias, CONV2_DS_BIAS_LSHIFT,CONV2_DS_OUT_RSHIFT,buffer2, 8, 8,(q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 8*8*160);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, 8, 160, conv4_pw_wt, 40, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 8, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1, 8*8*40);

  //CONV7 : DS + PW conv
  arm_convolve_HWC_q7_basic(buffer2, 8, 40, conv4_pw_wt, 120, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 8, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 8*8*120);
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_depthwise_separable_conv_HWC_q7_nonsquare(buffer1, 8, 8, 120, conv2_ds_wt, 120, 7, 7, 3, 3, 2, 2, conv2_ds_bias, CONV2_DS_BIAS_LSHIFT,CONV2_DS_OUT_RSHIFT,buffer2, 4, 4,(q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 4*4*120);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, 4, 120, conv4_pw_wt, 80, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 4, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1, 4*4*80);

  //CONV8 : DS + PW conv
  arm_convolve_HWC_q7_basic(buffer2, 4, 80, conv4_pw_wt, 240, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 4, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 4*4*240);
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_depthwise_separable_conv_HWC_q7_nonsquare(buffer1, 4, 4, 240, conv2_ds_wt, 240, 3, 3, 1, 1, 1, 1, conv2_ds_bias, CONV2_DS_BIAS_LSHIFT,CONV2_DS_OUT_RSHIFT,buffer2, 4, 4,(q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 4*4*240);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, 4, 240, conv4_pw_wt, 80, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 4, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1, 4*4*80);

  //CONV9 : DS + PW conv
  arm_convolve_HWC_q7_basic(buffer2, 4, 80, conv4_pw_wt, 240, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 4, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 4*4*240);
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_depthwise_separable_conv_HWC_q7_nonsquare(buffer1, 4, 4, 240, conv2_ds_wt, 240, 7, 7, 3, 3, 1, 1, conv2_ds_bias, CONV2_DS_BIAS_LSHIFT,CONV2_DS_OUT_RSHIFT,buffer2, 4, 4,(q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 4*4*240);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, 4, 240, conv4_pw_wt, 80, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 4, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1, 4*4*80);

  //CONV10 : DS + PW conv
  arm_convolve_HWC_q7_basic(buffer2, 4, 80, conv4_pw_wt, 320, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 4, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 4*4*320);
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_depthwise_separable_conv_HWC_q7_nonsquare(buffer1, 4, 4, 320, conv2_ds_wt, 320, 3, 3, 1, 1, 1, 1, conv2_ds_bias, CONV2_DS_BIAS_LSHIFT,CONV2_DS_OUT_RSHIFT,buffer2, 4, 4,(q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 4*4*320);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, 4, 320, conv4_pw_wt, 96, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 4, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1, 4*4*96);

  //CONV11 : DS + PW conv
  arm_convolve_HWC_q7_basic(buffer2, 4, 96, conv4_pw_wt, 288, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 4, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 4*4*288);
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_depthwise_separable_conv_HWC_q7_nonsquare(buffer1, 4, 4, 288, conv2_ds_wt, 288, 5, 5, 2, 2, 1, 1, conv2_ds_bias, CONV2_DS_BIAS_LSHIFT,CONV2_DS_OUT_RSHIFT,buffer2, 4, 4,(q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 4*4*288);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, 4, 288, conv4_pw_wt, 96, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 4, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1, 4*4*96);

  //CONV12 : DS + PW conv
  arm_convolve_HWC_q7_basic(buffer2, 4, 96, conv4_pw_wt, 288, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 4, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 4*4*288);
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_depthwise_separable_conv_HWC_q7_nonsquare(buffer1, 4, 4, 288, conv2_ds_wt, 288, 5, 5, 2, 2, 1, 1, conv2_ds_bias, CONV2_DS_BIAS_LSHIFT,CONV2_DS_OUT_RSHIFT,buffer2, 4, 4,(q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 4*4*288);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, 4, 288, conv4_pw_wt, 96, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 4, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1, 4*4*96);

  //CONV13 : DS + PW conv
  arm_convolve_HWC_q7_basic(buffer2, 4, 96, conv4_pw_wt, 384, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 4, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 4*4*384);
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_depthwise_separable_conv_HWC_q7_nonsquare(buffer1, 4, 4, 384, conv2_ds_wt, 384, 7, 7, 3, 3, 2, 2, conv2_ds_bias, CONV2_DS_BIAS_LSHIFT,CONV2_DS_OUT_RSHIFT,buffer2, 2, 2,(q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 2*2*384);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, 2, 384, conv4_pw_wt, 192, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 2, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1, 2*2*192);

  //CONV14 : DS + PW conv
  arm_convolve_HWC_q7_basic(buffer2, 2, 192, conv4_pw_wt, 576, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 2, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 2*2*576);
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_depthwise_separable_conv_HWC_q7_nonsquare(buffer1, 2, 2, 576, conv2_ds_wt, 576, 7, 7, 3, 3, 1, 1, conv2_ds_bias, CONV2_DS_BIAS_LSHIFT,CONV2_DS_OUT_RSHIFT,buffer2, 2, 2,(q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 2*2*576);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, 2, 576, conv4_pw_wt, 192, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 2, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1, 2*2*192);

  //CONV15 : DS + PW conv
  arm_convolve_HWC_q7_basic(buffer2, 2, 192, conv4_pw_wt, 576, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 2, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 2*2*576);
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_depthwise_separable_conv_HWC_q7_nonsquare(buffer1, 2, 2, 576, conv2_ds_wt, 576, 7, 7, 3, 3, 1, 1, conv2_ds_bias, CONV2_DS_BIAS_LSHIFT,CONV2_DS_OUT_RSHIFT,buffer2, 2, 2,(q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 2*2*576);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, 2, 576, conv4_pw_wt, 192, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 2, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1, 2*2*576);

  //CONV16 : DS + PW conv
  arm_convolve_HWC_q7_basic(buffer2, 2, 192, conv4_pw_wt, 768, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 2, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 2*2*768);
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_depthwise_separable_conv_HWC_q7_nonsquare(buffer1, 2, 2, 768, conv2_ds_wt, 768, 7, 7, 3, 3, 1, 1, conv2_ds_bias, CONV2_DS_BIAS_LSHIFT,CONV2_DS_OUT_RSHIFT,buffer2, 2, 2,(q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2, 2*2*768);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, 2, 768, conv4_pw_wt, 320, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, 2, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1, 2*2*320);

  t.stop();

  printf("total time : %.2f\n", duration<float>{t.elapsed_time()}.count()*1000.0);

  return duration<float>{t.elapsed_time()}.count()*1000.0;

}

float32_t run_nn_layer(q7_t* input_data, q7_t* output_data, q7_t* LSH_wt, uint8_t options) {
  using namespace std::chrono;

  Timer t;
  q7_t* buffer1 = scratch_buffer;
  q7_t* buffer2 = buffer1 + 32768;

#ifdef DEBUG_ON
  for (int j = 0; j < 3; j ++, puts(""))
    for (int i = 0; i < 3 * 32; i ++)
      printf("%hhd ", input_data[j * 3 * 32 + i]); puts("");
#endif

  /*
    padding the additional spaces of conv1_wt and conv1_bias.
  */

  for (int i = 0; i < 3*5*5*CONV1_OUT_CH; i ++)
    conv1_wt[i] = conv1_wt_old[i % 3*5*5*32];
  for (int i = 0; i < CONV1_OUT_CH; i ++)
    conv1_bias[i] = conv1_bias_old[i % 32];

  t.start();
   arm_convolve_HWC_q7_RGB_reuse(input_data, CONV1_IN_DIM, CONV1_IN_CH, conv1_wt, CONV1_OUT_CH, CONV1_KER_DIM, CONV1_PAD, CONV1_STRIDE, conv1_bias, CONV1_BIAS_LSHIFT, CONV1_OUT_RSHIFT, buffer1, CONV1_OUT_DIM, LSH_wt, LSH_L, LSH_H, (q15_t*)col_buffer);

  t.stop();

  return duration<float>{t.elapsed_time()}.count()*1000.0;
}
