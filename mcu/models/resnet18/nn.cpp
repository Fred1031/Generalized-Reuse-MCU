#include "nn.h"
#include "arm_math.h"
#include "dsp/matrix_functions.h"

static uint8_t mean_res[DATA_OUT_CH*DATA_OUT_DIM*DATA_OUT_DIM] = MEAN_DATA;

static q7_t conv1_wt_res_old[3*5*5*32] = CONV1_WT;
static q7_t conv1_wt_res[3*3*3*CONV1_OUT_CH];
static q7_t conv1_bias_res_old[32] = CONV1_BIAS;
static q7_t conv1_bias_res[CONV1_OUT_CH];
static q7_t proj_bias_res[LSH_H] = {0};

const q7_t conv2_wt_res[CONV2_IN_CH*CONV2_KER_DIM*CONV2_KER_DIM*CONV2_OUT_CH]=CONV2_WT;
const q7_t conv2_bias_res[CONV2_OUT_CH]={0};

const q7_t conv3_wt_res1[CONV3_IN_CH*CONV3_KER_DIM*CONV3_KER_DIM*CONV3_OUT_CH]=CONV2_WT;
const q7_t conv3_wt_res2[CONV3_IN_CH2*CONV3_KER_DIM*CONV3_KER_DIM*CONV3_OUT_CH]=CONV2_WT;
const q7_t conv3_bias_res[CONV3_OUT_CH]={0};

const q7_t conv4_wt_res1[CONV4_IN_CH*CONV4_KER_DIM*CONV4_KER_DIM*CONV4_OUT_CH]=CONV2_WT;
const q7_t conv4_wt_res2[CONV4_IN_CH2*CONV4_KER_DIM*CONV4_KER_DIM*CONV4_OUT_CH]=CONV2_WT;
const q7_t conv4_bias_res[CONV4_OUT_CH]={0};

const q7_t conv5_wt_res1[CONV5_IN_CH*CONV5_KER_DIM*CONV5_KER_DIM*CONV5_OUT_CH]=CONV2_WT;
const q7_t conv5_wt_res2[CONV5_IN_CH2*CONV5_KER_DIM*CONV5_KER_DIM*CONV5_OUT_CH]=CONV2_WT;
const q7_t conv5_bias_res[CONV5_OUT_CH]={0};

static q7_t ip1_wt_res[IP1_IN_DIM*IP1_OUT_DIM] = {0};
static q7_t ip1_bias_res[IP1_OUT_DIM] = {0};

q7_t col_buffer_res[6400];
q7_t scratch_buffer_res[81000];

void mean_subtract(q7_t* image_data) {
  for(int i=0; i<DATA_OUT_CH*DATA_OUT_DIM*DATA_OUT_DIM; i++) {
    image_data[i] = (q7_t)__SSAT( ((int)(image_data[i] - mean_res[i]) >> DATA_RSHIFT), 8);
  }
}

float32_t run_nn(q7_t* input_data, q7_t* output_data, q7_t* LSH_wt, uint8_t options) {
  using namespace std::chrono;

  Timer t;
  q7_t* buffer1 = scratch_buffer_res;
  q7_t* buffer2 = buffer1;
  mean_subtract(input_data);

#ifdef DEBUG_ON
  for (int j = 0; j < 3; j ++, puts(""))
    for (int i = 0; i < 3 * 32; i ++)
      printf("%hhd ", input_data[j * 3 * 32 + i]); puts("");
#endif

  uint32_t cmsis_nn_prog_s = us_ticker_read();
  uint16_t Round = 512;
  for (int i = 0; i < Round; i++){
    buffer1 = arm_nn_mat_mult_kernel_q7_q15(
        LSH_wt, (q15_t*)col_buffer_res, LSH_H, LSH_L, 0, 0,proj_bias_res, buffer1);
  }
  uint32_t cmsis_nn_prog_e = us_ticker_read();
  float cmsis_nn_prog_d = (float)(cmsis_nn_prog_e-cmsis_nn_prog_s)/1000;

  t.start();
    // conv1
    arm_convolve_HWC_q7_RGB(input_data, CONV1_IN_DIM, CONV1_IN_CH, conv1_wt_res, CONV1_OUT_CH, CONV1_KER_DIM, CONV1_PAD, CONV1_STRIDE, conv1_bias_res, CONV1_BIAS_LSHIFT, CONV1_OUT_RSHIFT, buffer1, CONV1_OUT_DIM, (q15_t*)col_buffer_res, NULL);

    arm_relu_q7(buffer1,CONV1_OUT_DIM*CONV1_OUT_DIM*CONV1_OUT_CH);

    // pool
    arm_maxpool_q7_HWC(buffer1, POOL1_IN_DIM, POOL1_IN_CH, POOL1_KER_DIM, POOL1_PAD, POOL1_STRIDE, POOL1_OUT_DIM, col_buffer_res, buffer2);

    // layer1: 2 blocks in total
    for(int i=0; i<2; i++) {
    // layer1-block1-conv1
      if (i == 1) {
        arm_convolve_HWC_q7_basic(buffer2, CONV2_IN_DIM, CONV2_IN_CH, conv2_wt_res, CONV2_OUT_CH, CONV2_KER_DIM, CONV2_PAD, CONV2_STRIDE, conv2_bias_res, CONV2_BIAS_LSHIFT, CONV2_OUT_RSHIFT, buffer1, CONV2_OUT_DIM, (q15_t*)col_buffer_res, NULL);
      }

      else {
          arm_convolve_HWC_q7_RGB_cluster(buffer2,    2,           374,          conv2_wt_res, 512, 3, CONV2_PAD, CONV2_STRIDE, conv2_bias_res, CONV2_BIAS_LSHIFT, CONV2_OUT_RSHIFT, buffer1, 2, LSH_wt, LSH_L, LSH_H);
      }

        // layer1-block1-relu
        arm_relu_q7(buffer1,CONV2_OUT_DIM*CONV2_OUT_DIM*CONV2_OUT_CH);

        // layer1-block1-conv2
        uint32_t timer_start = us_ticker_read();
        arm_convolve_HWC_q7_basic(buffer1, CONV2_IN_DIM, CONV2_IN_CH, conv2_wt_res, CONV2_OUT_CH, CONV2_KER_DIM, CONV2_PAD, CONV2_STRIDE, conv2_bias_res, CONV2_BIAS_LSHIFT, CONV2_OUT_RSHIFT, buffer2, CONV2_OUT_DIM, (q15_t*)col_buffer_res, NULL);
        uint32_t timer_end = us_ticker_read(); printf("original time %.2f ms\n", (float)(timer_end - timer_start) / 1000);

        // layer1-block1-relu
        arm_relu_q7(buffer2,CONV2_OUT_DIM*CONV2_OUT_DIM*CONV2_OUT_CH);
    }

    // layer2: 2 blocks in total
    // layer2-block1-conv1

    // layer2-block1-relu

    // layer2-block1-conv1

    // layer2-block1-relu

    for(int i=0; i<2; i++) {
      // layer2-block1-conv1
      arm_convolve_HWC_q7_basic(buffer2, CONV3_IN_DIM2, CONV3_IN_CH2, conv3_wt_res2, CONV3_OUT_CH, CONV3_KER_DIM, CONV3_PAD, CONV3_STRIDE2, conv3_bias_res, CONV3_BIAS_LSHIFT, CONV3_OUT_RSHIFT, buffer1, CONV3_OUT_DIM, (q15_t*)col_buffer_res, NULL);

      // layer2-block1-relu
      arm_relu_q7(buffer1,CONV3_OUT_DIM*CONV3_OUT_DIM*CONV3_OUT_CH);

      // layer2-block1-conv1
      arm_convolve_HWC_q7_basic(buffer1, CONV3_IN_DIM2, CONV3_IN_CH2, conv3_wt_res2, CONV3_OUT_CH, CONV3_KER_DIM, CONV3_PAD, CONV3_STRIDE2, conv3_bias_res, CONV3_BIAS_LSHIFT, CONV3_OUT_RSHIFT, buffer2, CONV3_OUT_DIM, (q15_t*)col_buffer_res, NULL);

      // layer2-block1-relu
      arm_relu_q7(buffer2,CONV3_OUT_DIM*CONV3_OUT_DIM*CONV3_OUT_CH);
    }

  // layer3: 2 blocks in total
  // layer3-block1-conv1

    // layer3-block1-relu

    // layer3-block1-conv1

    // layer3-block1-relu

    for(int i=0; i<2; i++) {
      // layer3-block1-conv1
      arm_convolve_HWC_q7_basic(buffer2, CONV4_IN_DIM2, CONV4_IN_CH2, conv4_wt_res2, CONV4_OUT_CH, CONV4_KER_DIM, CONV4_PAD, CONV4_STRIDE2, conv4_bias_res, CONV4_BIAS_LSHIFT, CONV4_OUT_RSHIFT, buffer1, CONV4_OUT_DIM, (q15_t*)col_buffer_res, NULL);

      // layer3-block1-relu
      arm_relu_q7(buffer1,CONV4_OUT_DIM*CONV4_OUT_DIM*CONV4_OUT_CH);

      // layer3-block1-conv1
      arm_convolve_HWC_q7_basic(buffer1, CONV4_IN_DIM2, CONV4_IN_CH2, conv4_wt_res2, CONV4_OUT_CH, CONV4_KER_DIM, CONV4_PAD, CONV4_STRIDE2, conv4_bias_res, CONV4_BIAS_LSHIFT, CONV4_OUT_RSHIFT, buffer2, CONV4_OUT_DIM, (q15_t*)col_buffer_res, NULL);

      // layer2-block1-relu
      arm_relu_q7(buffer2,CONV4_OUT_DIM*CONV4_OUT_DIM*CONV4_OUT_CH);
    }

    // layer4: 2 blocks in total

    // layer4-block1-relu

    // layer3-block1-conv1

    // layer3-block1-relu

    for(int i=0; i<2; i++) {
      // layer3-block1-conv1
      arm_convolve_HWC_q7_basic(buffer2, CONV5_IN_DIM2, CONV5_IN_CH2, conv5_wt_res2, CONV5_OUT_CH, CONV5_KER_DIM, CONV5_PAD, CONV5_STRIDE2, conv5_bias_res, CONV5_BIAS_LSHIFT, CONV5_OUT_RSHIFT, buffer1, CONV5_OUT_DIM, (q15_t*)col_buffer_res, NULL);

      // layer3-block1-relu
      arm_relu_q7(buffer1,CONV5_OUT_DIM*CONV5_OUT_DIM*CONV5_OUT_CH);

      // layer3-block1-conv1
      arm_convolve_HWC_q7_basic(buffer1, CONV5_IN_DIM2, CONV5_IN_CH2, conv5_wt_res2, CONV5_OUT_CH, CONV5_KER_DIM, CONV5_PAD, CONV5_STRIDE2, conv5_bias_res, CONV5_BIAS_LSHIFT, CONV5_OUT_RSHIFT, buffer2, CONV5_OUT_DIM, (q15_t*)col_buffer_res, NULL);

      // layer2-block1-relu
      arm_relu_q7(buffer2,CONV5_OUT_DIM*CONV5_OUT_DIM*CONV5_OUT_CH);
    }

    // fc
    arm_fully_connected_q7_opt(buffer2, ip1_wt_res, IP1_IN_DIM, IP1_OUT_DIM, IP1_BIAS_LSHIFT, IP1_OUT_RSHIFT, ip1_bias_res, buffer1, (q15_t*)col_buffer_res);

  t.stop();
  fflush( stdout );
  return duration<float>{t.elapsed_time()}.count()*1000.0;
}

float32_t run_nn_layer(q7_t* input_data, q7_t* output_data, q7_t* LSH_wt, uint8_t options) {
  using namespace std::chrono;

  Timer t;
  q7_t* buffer1 = scratch_buffer_res;
  q7_t* buffer2 = buffer1;
  mean_subtract(input_data);

#ifdef DEBUG_ON
  for (int j = 0; j < 3; j ++, puts(""))
    for (int i = 0; i < 3 * 32; i ++)
      printf("%hhd ", input_data[j * 3 * 32 + i]); puts("");
#endif

  uint32_t cmsis_nn_prog_s = us_ticker_read();
  uint16_t Round = 512;
  for (int i = 0; i < Round; i++){
    buffer1 = arm_nn_mat_mult_kernel_q7_q15(
        LSH_wt, (q15_t*)col_buffer_res, LSH_H, LSH_L, 0, 0,proj_bias_res, buffer1);
  }
  uint32_t cmsis_nn_prog_e = us_ticker_read();
  float cmsis_nn_prog_d = (float)(cmsis_nn_prog_e-cmsis_nn_prog_s)/1000;

  t.start();
   arm_convolve_HWC_q7_basic(buffer1, CONV2_IN_DIM, CONV2_IN_CH, conv2_wt_res, CONV2_OUT_CH, CONV2_KER_DIM, CONV2_PAD, CONV2_STRIDE, conv2_bias_res, CONV2_BIAS_LSHIFT, CONV2_OUT_RSHIFT, buffer2, CONV2_OUT_DIM, (q15_t*)col_buffer_res, NULL);

    arm_convolve_HWC_q7_RGB_reuse(buffer2, CONV2_IN_DIM, CONV2_IN_CH, conv2_wt_res, CONV2_OUT_CH, CONV2_KER_DIM, CONV2_PAD, CONV2_STRIDE, conv2_bias_res, CONV2_BIAS_LSHIFT, CONV2_OUT_RSHIFT, buffer1, CONV2_OUT_DIM, LSH_wt, LSH_L, LSH_H, (q15_t*)col_buffer_res);

  t.stop();

  return duration<float>{t.elapsed_time()}.count()*1000.0;
}
