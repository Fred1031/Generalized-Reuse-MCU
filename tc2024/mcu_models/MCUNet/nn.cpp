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
const q7_t final_fc_wt[CONV5_OUT_CH*OUT_DIM]=CONV5_WT1;
const q7_t final_fc_bias[OUT_DIM]={0};

q7_t col_buffer[6400];
q7_t scratch_buffer[32*32*32*2];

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

    arm_convolve_HWC_q7_RGB(input_data, CONV1_IN_DIM, CONV1_IN_CH, conv1_wt, CONV1_OUT_CH, CONV1_KER_DIM, CONV1_PAD, CONV1_STRIDE, conv1_bias, CONV1_BIAS_LSHIFT, CONV1_OUT_RSHIFT, buffer1, CONV1_OUT_DIM, (q15_t*)col_buffer, NULL);

  arm_relu_q7(buffer1,CONV1_OUT_DIM*CONV1_OUT_DIM*CONV1_OUT_CH);

  //CONV2 : DS + PW conv
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_depthwise_separable_conv_HWC_q7_nonsquare(buffer1,CONV2_IN_X,CONV2_IN_Y,CONV1_OUT_CH,conv2_ds_wt,CONV1_OUT_CH,CONV2_DS_KX,CONV2_DS_KY,CONV2_DS_PX,CONV2_DS_PY,CONV2_DS_SX,CONV2_DS_SY,conv2_ds_bias,CONV2_DS_BIAS_LSHIFT,CONV2_DS_OUT_RSHIFT,buffer2,CONV2_OUT_X,CONV2_OUT_Y,(q15_t*)col_buffer, NULL);
  t.start(); t.stop(); printf("recorded time : %.2f\n", duration<float>{t.elapsed_time()}.count()*1000.0);

  arm_relu_q7(buffer2,CONV2_OUT_X*CONV2_OUT_Y*CONV1_OUT_CH);

  arm_convolve_HWC_q7_basic(buffer2, CONV2_OUT_X, CONV1_OUT_CH, conv2_pw_wt, CONV2_OUT_CH, 1, 0, 1, conv2_pw_bias, CONV2_PW_BIAS_LSHIFT, CONV2_PW_OUT_RSHIFT, buffer1, CONV2_OUT_X, (q15_t*)col_buffer, NULL);

  arm_relu_q7(buffer1,CONV2_OUT_X*CONV2_OUT_Y*CONV2_OUT_CH);

  /*fully connected*/

  //CONV3 : DS + PW conv

  //mobile_inverted_conv
  t.start();
  arm_convolve_HWC_q7_basic(buffer1, 32, 16, conv3_pw_wt, 64, 1, 0, 1, conv3_pw_wt, CONV2_BIAS_LSHIFT, CONV2_OUT_RSHIFT, buffer1, CONV3_OUT_X, (q15_t*)col_buffer, NULL);
  t.stop(); printf("recorded time : %.2f\n", duration<float>{t.elapsed_time()}.count()*1000.0);

  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_convolve_HWC_q7_basic(buffer1, CONV3_IN_X, CONV2_OUT_CH, conv3_ds_wt, CONV2_OUT_CH, CONV3_DS_KX, CONV3_DS_PX, CONV3_DS_SX, conv3_ds_bias, CONV3_DS_BIAS_LSHIFT, CONV3_DS_OUT_RSHIFT, buffer2, CONV3_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2,CONV3_OUT_X*CONV3_OUT_Y*CONV2_OUT_CH);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, CONV3_OUT_X, CONV2_OUT_CH, conv3_pw_wt, CONV3_OUT_CH, 1, 0, 1, conv3_pw_bias, CONV3_PW_BIAS_LSHIFT, CONV3_PW_OUT_RSHIFT, buffer1, CONV3_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV3_OUT_X*CONV3_OUT_Y*CONV3_OUT_CH);

  //CONV4 : DS + PW conv
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_convolve_HWC_q7_basic(buffer1, CONV4_IN_X, CONV3_OUT_CH, conv4_ds_wt, CONV3_OUT_CH, CONV4_DS_KX, CONV4_DS_PX, CONV4_DS_SX, conv4_ds_bias, CONV4_DS_BIAS_LSHIFT, CONV4_DS_OUT_RSHIFT, buffer2, CONV4_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2,CONV4_OUT_X*CONV4_OUT_Y*CONV3_OUT_CH);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, CONV4_OUT_X, CONV3_OUT_CH, conv4_pw_wt, CONV4_OUT_CH, 1, 0, 1, conv4_pw_bias, CONV4_PW_BIAS_LSHIFT, CONV4_PW_OUT_RSHIFT, buffer1, CONV4_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV4_OUT_X*CONV4_OUT_Y*CONV4_OUT_CH);

  //CONV5 : DS + PW conv
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_convolve_HWC_q7_basic(buffer1, CONV5_IN_X, CONV4_OUT_CH, conv5_ds_wt, CONV4_OUT_CH, CONV5_DS_KX, CONV5_DS_PX, CONV5_DS_SX, conv5_ds_bias, CONV5_DS_BIAS_LSHIFT, CONV5_DS_OUT_RSHIFT, buffer2, CONV5_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2,CONV5_OUT_X*CONV5_OUT_Y*CONV4_OUT_CH);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, CONV5_OUT_X, CONV4_OUT_CH, conv5_pw_wt, CONV5_OUT_CH, 1, 0, 1, conv5_pw_bias, CONV5_PW_BIAS_LSHIFT, CONV5_PW_OUT_RSHIFT, buffer1, CONV5_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV5_OUT_X*CONV5_OUT_Y*CONV5_OUT_CH);

  //CONV6 : DS + PW conv
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_convolve_HWC_q7_basic(buffer1, CONV6_IN_X, CONV5_OUT_CH, conv5_ds_wt, CONV5_OUT_CH, CONV6_DS_KX, CONV6_DS_PX, CONV6_DS_SX, conv5_ds_bias, CONV6_DS_BIAS_LSHIFT, CONV6_DS_OUT_RSHIFT, buffer2, CONV6_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2,CONV6_OUT_X*CONV6_OUT_Y*CONV5_OUT_CH);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, CONV6_OUT_X, CONV5_OUT_CH, conv5_pw_wt, CONV6_OUT_CH, 1, 0, 1, conv5_pw_bias, CONV6_PW_BIAS_LSHIFT, CONV6_PW_OUT_RSHIFT, buffer1, CONV6_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV6_OUT_X*CONV6_OUT_Y*CONV6_OUT_CH);

  //CONV7 : DS + PW conv
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_convolve_HWC_q7_basic(buffer1, CONV7_IN_X, CONV6_OUT_CH, conv5_ds_wt, CONV6_OUT_CH, CONV7_DS_KX, CONV7_DS_PX, CONV7_DS_SX, conv5_ds_bias, CONV7_DS_BIAS_LSHIFT, CONV5_DS_OUT_RSHIFT, buffer2, CONV7_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2,CONV7_OUT_X*CONV7_OUT_Y*CONV6_OUT_CH);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, CONV7_OUT_X, CONV6_OUT_CH, conv5_pw_wt, CONV7_OUT_CH, 1, 0, 1, conv5_pw_bias, CONV7_PW_BIAS_LSHIFT, CONV7_PW_OUT_RSHIFT, buffer1, CONV7_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV7_OUT_X*CONV7_OUT_Y*CONV7_OUT_CH);

  //CONV8 : DS + PW conv
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_convolve_HWC_q7_basic(buffer1, CONV8_IN_X, CONV7_OUT_CH, conv5_ds_wt, CONV7_OUT_CH, CONV8_DS_KX, CONV8_DS_PX, CONV8_DS_SX, conv5_ds_bias, CONV8_DS_BIAS_LSHIFT, CONV8_DS_OUT_RSHIFT, buffer2, CONV8_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2,CONV8_OUT_X*CONV8_OUT_Y*CONV7_OUT_CH);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, CONV8_OUT_X, CONV7_OUT_CH, conv5_pw_wt, CONV8_OUT_CH, 1, 0, 1, conv5_pw_bias, CONV8_PW_BIAS_LSHIFT, CONV8_PW_OUT_RSHIFT, buffer1, CONV8_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV8_OUT_X*CONV8_OUT_Y*CONV8_OUT_CH);

  //CONV9 : DS + PW conv
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_convolve_HWC_q7_basic(buffer1, CONV9_IN_X, CONV8_OUT_CH, conv5_ds_wt, CONV8_OUT_CH, CONV9_DS_KX, CONV9_DS_PX, CONV9_DS_SX, conv5_ds_bias, CONV9_DS_BIAS_LSHIFT, CONV9_DS_OUT_RSHIFT, buffer2, CONV9_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2,CONV9_OUT_X*CONV9_OUT_Y*CONV8_OUT_CH);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, CONV9_OUT_X, CONV8_OUT_CH, conv5_pw_wt, CONV9_OUT_CH, 1, 0, 1, conv5_pw_bias, CONV9_PW_BIAS_LSHIFT, CONV9_PW_OUT_RSHIFT, buffer1, CONV9_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV9_OUT_X*CONV9_OUT_Y*CONV9_OUT_CH);

  //CONV10 : DS + PW conv
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_convolve_HWC_q7_basic(buffer1, CONV10_IN_X, CONV9_OUT_CH, conv5_ds_wt, CONV9_OUT_CH, CONV10_DS_KX, CONV10_DS_PX, CONV10_DS_SX, conv5_ds_bias, CONV10_DS_BIAS_LSHIFT, CONV10_DS_OUT_RSHIFT, buffer2, CONV10_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2,CONV10_OUT_X*CONV10_OUT_Y*CONV9_OUT_CH);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, CONV10_OUT_X, CONV9_OUT_CH, conv5_pw_wt, CONV10_OUT_CH, 1, 0, 1, conv5_pw_bias, CONV10_PW_BIAS_LSHIFT, CONV10_PW_OUT_RSHIFT, buffer1, CONV10_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV10_OUT_X*CONV10_OUT_Y*CONV10_OUT_CH);

  //CONV11 : DS + PW conv
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_convolve_HWC_q7_basic(buffer1, CONV11_IN_X, CONV10_OUT_CH, conv5_ds_wt, CONV10_OUT_CH, CONV11_DS_KX, CONV11_DS_PX, CONV11_DS_SX, conv5_ds_bias, CONV11_DS_BIAS_LSHIFT, CONV11_DS_OUT_RSHIFT, buffer2, CONV11_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2,CONV11_OUT_X*CONV11_OUT_Y*CONV10_OUT_CH);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, CONV11_OUT_X, CONV10_OUT_CH, conv5_pw_wt, CONV11_OUT_CH, 1, 0, 1, conv5_pw_bias, CONV11_PW_BIAS_LSHIFT, CONV11_PW_OUT_RSHIFT, buffer1, CONV11_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV11_OUT_X*CONV11_OUT_Y*CONV11_OUT_CH);

  //CONV12 : DS + PW conv
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_convolve_HWC_q7_basic(buffer1, CONV12_IN_X, CONV11_OUT_CH, conv5_ds_wt, CONV11_OUT_CH, CONV12_DS_KX, CONV12_DS_PX, CONV12_DS_SX, conv5_ds_bias, CONV12_DS_BIAS_LSHIFT, CONV12_DS_OUT_RSHIFT, buffer2, CONV12_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2,CONV12_OUT_X*CONV12_OUT_Y*CONV11_OUT_CH);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, CONV12_OUT_X, CONV11_OUT_CH, conv5_pw_wt, CONV12_OUT_CH, 1, 0, 1, conv5_pw_bias, CONV12_PW_BIAS_LSHIFT, CONV12_PW_OUT_RSHIFT, buffer1, CONV12_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV12_OUT_X*CONV12_OUT_Y*CONV12_OUT_CH);

  //CONV13 : DS + PW conv
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_convolve_HWC_q7_basic(buffer1, CONV13_IN_X, CONV12_OUT_CH, conv5_ds_wt, CONV12_OUT_CH, CONV13_DS_KX, CONV13_DS_PX, CONV13_DS_SX, conv5_ds_bias, CONV13_DS_BIAS_LSHIFT, CONV13_DS_OUT_RSHIFT, buffer2, CONV13_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2,CONV13_OUT_X*CONV13_OUT_Y*CONV12_OUT_CH);
  //Pointwise conv
  arm_convolve_HWC_q7_basic(buffer2, CONV13_OUT_X, CONV12_OUT_CH, conv5_pw_wt, CONV13_OUT_CH, 1, 0, 1, conv5_pw_bias, CONV13_PW_BIAS_LSHIFT, CONV13_PW_OUT_RSHIFT, buffer1, CONV13_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer1,CONV13_OUT_X*CONV13_OUT_Y*CONV13_OUT_CH);

  //CONV14 : DS + PW conv
  //Depthwise separable conv (batch norm params folded into conv wts/bias)
  arm_convolve_HWC_q7_basic(buffer1, CONV14_IN_X, CONV13_OUT_CH, conv5_ds_wt, CONV13_OUT_CH, CONV14_DS_KX, CONV14_DS_PX, CONV14_DS_SX, conv5_ds_bias, CONV14_DS_BIAS_LSHIFT, CONV14_DS_OUT_RSHIFT, buffer2, CONV14_OUT_X, (q15_t*)col_buffer, NULL);
  arm_relu_q7(buffer2,CONV14_OUT_X*CONV14_OUT_Y*CONV13_OUT_CH);

  arm_convolve_HWC_q7_basic(buffer2, CONV14_OUT_X, CONV13_OUT_CH, conv5_pw_wt, CONV14_OUT_CH, 1, 0, 1, conv5_pw_bias, CONV14_PW_BIAS_LSHIFT, CONV14_PW_OUT_RSHIFT, buffer1, CONV14_OUT_X, (q15_t*)col_buffer, NULL);

  arm_relu_q7(buffer1,CONV14_OUT_X*CONV14_OUT_Y*CONV14_OUT_CH);

  arm_fully_connected_q7(buffer1, final_fc_wt, CONV14_OUT_CH, OUT_DIM, FINAL_FC_BIAS_LSHIFT, FINAL_FC_OUT_RSHIFT, final_fc_bias, output_data, (q15_t*)col_buffer);
t.stop();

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
