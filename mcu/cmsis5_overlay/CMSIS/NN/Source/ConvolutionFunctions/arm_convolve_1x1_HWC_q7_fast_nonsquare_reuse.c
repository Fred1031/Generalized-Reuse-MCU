/*
 * Copyright (C) 2010-2021 Arm Limited or its affiliates. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the License); you may
 * not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an AS IS BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * Modified for "Generalizing Reuse Patterns for Efficient DNN on Microcontrollers"
 * (generalized reuse patterns); based on CMSIS-NN arm_convolve_1x1_HWC_q7_fast_nonsquare.c.
 */

/* ----------------------------------------------------------------------
 * Project:      CMSIS NN Library
 * Title:        arm_convolve_1x1_HWC_q7_fast_nonsquare.c
 * Description:  Fast Q7 version of 1x1 convolution (non-square shape)
 *
 * $Date:        July 20, 2021
 * $Revision:    V.1.1.2
 *
 * Target Processor:  Cortex-M cores
 *
 * -------------------------------------------------------------------- */

#include "arm_nnfunctions.h"
#include "arm_nnsupportfunctions.h"
#include "arm_math.h"
#include "parameter.h"
#include "dsp/matrix_functions.h"

/**
 *  @ingroup groupNN
 */

/**
 * @addtogroup NNConv
 * @{
 */

/**
 * @brief Fast Q7 version of 1x1 convolution (non-sqaure shape)
 * @param[in]       Im_in        pointer to input tensor
 * @param[in]       dim_im_in_x  input tensor dimention x
 * @param[in]       dim_im_in_y  input tensor dimention y
 * @param[in]       ch_im_in     number of input tensor channels
 * @param[in]       wt           pointer to kernel weights
 * @param[in]       ch_im_out    number of filters, i.e., output tensor channels
 * @param[in]       dim_kernel_x filter kernel size x
 * @param[in]       dim_kernel_y filter kernel size y
 * @param[in]       padding_x    padding size x
 * @param[in]       padding_y    padding size y
 * @param[in]       stride_x     convolution stride x
 * @param[in]       stride_y     convolution stride y
 * @param[in]       bias         pointer to bias
 * @param[in]       bias_shift   amount of left-shift for bias
 * @param[in]       out_shift    amount of right-shift for output
 * @param[in,out]   Im_out       pointer to output tensor
 * @param[in]       dim_im_out_x output tensor dimension x
 * @param[in]       dim_im_out_y output tensor dimension y
 * @param[in,out]   bufferA      pointer to buffer space for input
 * @param[in,out]   bufferB      pointer to buffer space for output
 * @return     The function returns either
 * <code>ARM_MATH_SIZE_MISMATCH</code> or <code>ARM_MATH_SUCCESS</code> based on the outcome of size checking.
 *
 * This function is optimized for convolution with 1x1 kernel size (i.e., dim_kernel_x=1
 * and dim_kernel_y=1). It can be used for the second half of MobileNets [1] after depthwise
 * separable convolution.
 *
 * This function is the version with full list of optimization tricks, but with
 * some constraints:
 *   ch_im_in is multiple of 4
 *   ch_im_out is multiple of 2
 *
 * [1] MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications
 * https://arxiv.org/abs/1704.04861
 */

#define PRINT

static q7_t buf[32 * 32 * 3 * 5 * 5];

static q7_t proj_buf[(32*32)*LSH_H];
static uint16_t clusterID_buf[(32*32)*1];
static q15_t cnt_buf[LSH_2_to_H*1 + 16];
static uint16_t reverseID_buf[(LSH_2_to_H + 16) * 1];
static q7_t cen_buf[(LSH_2_to_H + 16) * LSH_L];
static q7_t tempRes_buf[(LSH_2_to_H + 16) * 256];

arm_status arm_convolve_1x1_HWC_q7_fast_nonsquare_reuse(const q7_t *Im_in,
                                                  const uint16_t dim_im_in_x,
                                                  const uint16_t dim_im_in_y,
                                                  const uint16_t ch_im_in,
                                                  const q7_t *wt,
                                                  const uint16_t ch_im_out,
                                                  const uint16_t dim_kernel_x,
                                                  const uint16_t dim_kernel_y,
                                                  const uint16_t padding_x,
                                                  const uint16_t padding_y,
                                                  const uint16_t stride_x,
                                                  const uint16_t stride_y,
                                                  const q7_t *bias,
                                                  const uint16_t bias_shift,
                                                  const uint16_t out_shift,
                                                  q7_t *Im_out,
                                                  const uint16_t dim_im_out_x,
                                                  const uint16_t dim_im_out_y,
                                                  const q7_t* LSH_wt,
                                                  q15_t *bufferA,
                                                  q7_t *bufferB)
{
    (void)bufferB;
#if defined(ARM_MATH_DSP) && !defined(ARM_MATH_MVEI)
    /* Run the following code for Cortex-M4 and Cortex-M7 */
    (void)dim_im_in_y;
    int16_t i_out_y, i_out_x;
    int16_t i_ch_out;

    /* -----------------------
     *  Here we use bufferA as q15_t internally as computation are done with q15_t level
     *  im2col are done to output in q15_t format from q7_t input
     */

    q15_t *pBuffer = bufferA;
    q7_t *pOut = Im_out;

    uint16_t dim_im_in = dim_im_in_x;
    uint16_t dim_im_out = dim_im_out_x;

    uint16_t n_sub = N_SUB_VEC;

    const q7_t *pwt = wt;

    uint16_t L = LSH_L;
    uint16_t H = LSH_H;

    uint32_t all_s = us_ticker_read();
    float all_d = 0;
    float sub_d = 0;
    float slice_d = 0;
    float proj_d = 0;
    float transID_d = 0;
    float centroid_d = 0;
    float tempRs_d = 0;
    float recover_d = 0;

	q7_t *data_row = buf;

#ifdef PROFILE
    uint32_t im2col_s = us_ticker_read();
#endif

	int channels = ch_im_in;
    for (int w_out = 0; w_out < dim_im_out_x; w_out ++) for (int h_out = 0; h_out < dim_im_out_y; h_out ++) {
		int h_in = h_out;
		int w_in = w_out;

		q7_t *im = Im_in + (h_in * dim_im_in_y + w_in) * ch_im_in;

		int kernel_height = dim_kernel_y, kernel_width = dim_kernel_x;

        #define FASTER
		#ifdef FASTER

        int matrix_offset = 0, matrix_id = 0;

        q7_t *tmp_data = data_row + (h_out * dim_im_in_y + w_out) * L;
		q7_t *tmp_im = im;

			tmp_im = im + dim_im_in_y * channels;

				int h = h_in;
				int w = w_in;

				for (int channel_in = 0; channel_in < ch_im_in; channel_in ++) {

                    /*
					data_row[((matrix_id * dim_im_in + h_out) * dim_im_in + w_out) * L + matrix_offset]
						=
                        */

                    *tmp_data = *tmp_im
					;

					tmp_im ++;

                    matrix_offset ++;
                    tmp_data ++;

                    if (matrix_offset == L) {
                        matrix_offset = 0;
                        matrix_id ++;
                        tmp_data -= L;
                        tmp_data += dim_im_in_x * dim_im_in_y * L;
                    }
				}

        #else

				int h = h_in;
				int w = w_in;

				for (int channel_in = 0; channel_in < ch_im_in; channel_in ++) {

					int row_offset = channel_in;
					int matrix_offset = row_offset % L;
					int matrix_id = row_offset / L;

					data_row[((matrix_id * dim_im_in + h_out) * dim_im_in + w_out) * L + matrix_offset]
						= im[channel_in]
						;

				}
                #endif
	}

    q7_t status;

#ifdef PROFILE
    uint32_t im2col_e = us_ticker_read();
#endif

    for (int n = 0; n < n_sub; n++){

#ifdef PROFILE
        uint32_t sub_s = us_ticker_read();
#endif
		arm_memset_q7((q7_t *)proj_buf, 0, 32 * 32 * LSH_H * sizeof(q7_t));
        arm_memset_q7((q7_t *)cnt_buf, 0, (LSH_2_to_H + 16) * sizeof(q15_t));
        arm_memset_q7((q7_t *)reverseID_buf, 0, (LSH_2_to_H + 16) * sizeof(q15_t));
		arm_memset_q7((q7_t *)cen_buf, 0, (LSH_2_to_H + 16) * LSH_L * sizeof(q7_t));

		arm_memset_q7((q7_t *)tempRes_buf, 0, (LSH_2_to_H + 16) * ch_im_out * sizeof(q7_t));
#ifdef DEBUG_ON
		printf("n = %d\n ----------------\n", n);
#endif

#ifdef PROFILE
        uint32_t slice_s = us_ticker_read();
#endif

		q7_t *sub_im2col_buf = data_row + n * 32 * 32 * L;

#ifdef DEBUG_ON
		puts("im2col [1] = \n");
		for (int i = 0; i < L; i ++)
			printf("%d ", sub_im2col_buf[i]); puts("");
#endif

#ifdef DEBUG_ON
		printf("slice done!\n");
#endif

#ifdef PROFILE
        uint32_t slice_e = us_ticker_read();
        slice_d += (float)(slice_e-slice_s)/1000;
#endif
#ifdef PROFILE
        uint32_t proj_s = us_ticker_read();
#endif

    #define CMSIS_PROJ
    #ifndef CMSIS_PROJ
        arm_matrix_instance_q7 w;
        arm_matrix_instance_q7 im2col;
        arm_matrix_instance_q7 fp;
        arm_mat_init_q7(&w, LSH_L, LSH_H, (q7_t *)LST_wt);
        arm_mat_init_q7(&im2col, 32*32, LSH_L, (q7_t *)sub_im2col_buf);
        arm_mat_init_q7(&fp, 32*32, LSH_H, (q7_t *)proj_buf);
        arm_mat_mult_q7(&im2col, &w, &fp, &status);
    #else

        q15_t *pBuffer = bufferA;
        q7_t *projection_out = proj_buf;
        for (int out_x = 0; out_x < 1024; out_x ++) {

#ifdef AGGRESIVE
            for (int out_y = 0; out_y < LSH_L / 4 + 1; out_y ++ ){
                const q7_t *pPixel = sub_im2col_buf + out_x * LSH_L + out_y * 4;

                q31_t buf = arm_nn_read_q7x4(pPixel);

                union arm_nnword top;
                union arm_nnword bottom;

                top.word = __SXTB16(buf);
                bottom.word = __SXTB16(__ROR(buf, 8));

                /*
                    *  little-endian, | 4th | 3rd  | 2nd  | 1st  |
                    *                MSB                         LSB
                    *   top | 3rd | 1st |; bottom | 4th | 2nd |
                    *
                    *  version 1, need to swap 2nd and 3rd weight
                    * *__SIMD32(pBuffer) = top.word;
                    * *(pBuffer+2) = bottom.half_words[0];
                    *
                    *  version 2, no weight shuffling required
                    */

                int32_t packed_word1 = __PKHTB(top.word, bottom.word, 16);
                int32_t packed_word2 = __PKHBT(bottom.word, top.word, 16);

                arm_memcpy_q7((q7_t *)pBuffer, (q7_t *)&packed_word1, 4);
                arm_memcpy_q7((q7_t *)pBuffer, (q7_t *)&packed_word2, 4);
                pBuffer += 4;
            }

            pBuffer --;

            if (pBuffer == bufferA + 2 * LSH_L) {
                projection_out = arm_nn_mat_mult_kernel_q7_q15(
                    LST_wt, bufferA, LSH_H, LSH_L, bias_shift, out_shift, bias, projection_out
                );
                /* counter reset */
                pBuffer = bufferA;
            }
        }

#else
            for (int out_y = 0; out_y < LSH_L / 3; out_y ++ ){
                const q7_t *pPixel = sub_im2col_buf + (out_x * LSH_L / 3 + out_y) * 3;

                q31_t buf = arm_nn_read_q7x4(pPixel);

                union arm_nnword top;
                union arm_nnword bottom;

                top.word = __SXTB16(buf);
                bottom.word = __SXTB16(__ROR(buf, 8));

#ifndef ARM_MATH_BIG_ENDIAN
                /*
                    *  little-endian, | omit | 3rd  | 2nd  | 1st  |
                    *                MSB                         LSB
                    *   top | 3rd | 1st |; bottom | omit | 2nd |
                    *
                    *  version 1, need to swap 2nd and 3rd weight
                    * *__SIMD32(pBuffer) = top.word;
                    * *(pBuffer+2) = bottom.half_words[0];
                    *
                    *  version 2, no weight shuffling required
                    */
                *pBuffer++ = top.half_words[0];
                int32_t packed_word = __PKHBT(bottom.word, top.word, 0);
                arm_memcpy_q7((q7_t *)pBuffer, (q7_t *)&packed_word, 4);
#else
                /*
                    *  big-endian,    | 1st  | 2nd  | 3rd  | omit |
                    *                MSB                         LSB
                    *  top | 2nd | omit |; bottom | 1st | 3rd |
                    *
                    *  version 1, need to swap 2nd and 3rd weight
                    * *__SIMD32(pBuffer) = bottom.word;
                    * *(pBuffer+2) = top.half_words[1];
                    *
                    *  version 2, no weight shuffling required
                    */
                *pBuffer++ = bottom.half_words[0];
                int32_t packed_word = __PKHTB(top.word, bottom.word, 0);
                arm_memcpy_q7((q7_t *)pBuffer, (q7_t *)&packed_word, 4);
#endif
                pBuffer += 2;
            }

            if (pBuffer == bufferA + 2 * LSH_L) {
                projection_out = arm_nn_mat_mult_kernel_q7_q15(
                    LSH_wt, bufferA, LSH_H, LSH_L, bias_shift, out_shift, bias, projection_out
                );
                /* counter reset */
                pBuffer = bufferA;
            }
        }
    #endif

    #endif

#ifdef PROFILE
        uint32_t proj_e = us_ticker_read();
        proj_d += (float)(proj_e-proj_s)/1000;
#endif

#ifdef DEBUG_ON
		printf("projection done!\n");
#endif

#ifdef PROFILE
        uint32_t transID_s = us_ticker_read();
#endif
        for (int i = 0; i < dim_im_out_x*dim_im_out_y; i++){
            uint16_t id = 0;
            for (int j = 0; j < LSH_H; j++){
                if (proj_buf[i*LSH_H+j] > 0) id |= (1 << j);
            }
            clusterID_buf[i] = id;

        }
        #ifdef PROFILE
        uint32_t transID_e = us_ticker_read();
        transID_d += (float)(transID_e-transID_s)/1000;
        #endif

#ifdef DEBUG_ON
		printf("clustering done!\n");
#endif

        #ifdef PROFILE
        uint32_t centroid_s = us_ticker_read();
        #endif

        /* count first met vector as centroid */
        uint16_t* cid = clusterID_buf;
        q15_t* cnt = cnt_buf;
        q7_t* in2 = cen_buf;
        q15_t num = 0;

        q15_t stack_pointer = 0;
		q7_t *centroid_pointer = cen_buf;

        for (int i = 0; i < dim_im_out_x * dim_im_out_y; i ++) {

            /* initial sub_im2col */
            q7_t  *vector_pointer = sub_im2col_buf + (i * LSH_L);
            uint16_t cluster_id = clusterID_buf[i];

            /* reverse index */
            uint16_t reverse_id = reverseID_buf[cluster_id];

            /* two stacks */

            if (!reverse_id) {
                arm_add_q7(vector_pointer, centroid_pointer, centroid_pointer, LSH_L);
				cnt_buf[stack_pointer] = cluster_id;
                reverseID_buf[cluster_id] = stack_pointer;

				stack_pointer ++;
				centroid_pointer += LSH_L;
            }

        }

        num = stack_pointer;

#ifdef DEBUG_ON
		printf("stack pointer = %d num = %d\n", stack_pointer, num);
		printf("centroid done\n");
#endif
        #ifdef PROFILE
        uint32_t centroid_e = us_ticker_read();
        centroid_d += (float)(centroid_e-centroid_s)/1000;

        uint32_t tempRs_s = us_ticker_read();
        #endif
        // centroid matrix times the weight sub-matrix

        arm_matrix_instance_q7 wt_p;
        arm_mat_init_q7(&wt_p, LSH_L, ch_im_out, pwt+(ch_im_out*n*LSH_L));
        arm_matrix_instance_q7 cen_mat;
        arm_mat_init_q7(&cen_mat, num, LSH_L, (q7_t *)cen_buf);
        arm_matrix_instance_q7 tempRes_mat;
        arm_mat_init_q7(&tempRes_mat, num, ch_im_out, (q7_t *)tempRes_buf);
        arm_mat_mult_q7(&cen_mat, &wt_p, &tempRes_mat, &status);

        #ifdef PROFILE
        uint32_t tempRs_e = us_ticker_read();
        tempRs_d += (float)(tempRs_e-tempRs_s)/1000;
        #endif

		/**
		 * recovery stage.
		 */
        #ifdef PROFILE
        uint32_t recover_s = us_ticker_read();
        #endif
        cid = clusterID_buf;
        q7_t* pOut = Im_out;
		for (int i = 0; i < dim_im_out * dim_im_out; i ++) {
			q7_t *tmp_result = tempRes_buf;
		 	uint16_t cluster_id = clusterID_buf[i];
			uint16_t reverse_id = reverseID_buf[cluster_id];

#ifdef DEBUG_ON
			if (i == 0) {
				puts("pOut [1] = \n");
				for (int j = 0; j < ch_im_out; j ++)
					printf("%d ", pOut[j]);
				puts("");
			}
#endif

			tmp_result += reverse_id * ch_im_out;
			arm_add_q7(tmp_result, pOut, pOut, ch_im_out);

#ifdef DEBUG_ON
			if (i == 0) {
				puts("pOut [1] = \n");
				for (int j = 0; j < ch_im_out; j ++)
					printf("%d ", pOut[j]);
				puts("");
			}
#endif

			pOut += ch_im_out;
		}

#ifdef DEBUG_ON
		printf("recovery done!\n");
#endif

        #ifdef PROFILE
        uint32_t recover_e = us_ticker_read();
        recover_d += (float)(recover_e-recover_s)/1000;

        uint32_t sub_e = us_ticker_read();
        sub_d += (float)(sub_e-sub_s)/1000;
        #endif
    }

    uint32_t all_e = us_ticker_read();
    all_d = (float)(all_e-all_s)/1000;

    #ifdef PROFILE
	printf("im2col = %.2f ms\n", (float)(im2col_e - im2col_s) / 1000);

    printf("All %.2f ms; Each sub: %.2f ms; slice: %.2f ms; projection: %.2f ms; trans ID: %.2f ms; build centroid: %.2f ms; centroid mult sub wt: %.2f ms; recovery: %.2f ms; \r\n",
            all_d,
            sub_d/n_sub,
            slice_d/n_sub,
            proj_d/n_sub,
            transID_d/n_sub,
            centroid_d/n_sub,
            tempRs_d/n_sub,
            recover_d/n_sub
    );
    #endif

    #ifdef PRINT
    printf("All %.2f ms\n", all_d);
    #endif

    return (ARM_MATH_SUCCESS);

    for (i_out_y = 0; i_out_y < dim_im_out_y; i_out_y++)
    {
        for (i_out_x = 0; i_out_x < dim_im_out_x; i_out_x++)
        {
            /* This part implements the im2col function */
            arm_q7_to_q15_reordered_no_shift(
                (q7_t *)Im_in + (i_out_y * dim_im_in_x + i_out_x) * ch_im_in, pBuffer, ch_im_in);
            pBuffer += ch_im_in;

            if (pBuffer == bufferA + 2 * ch_im_in * dim_kernel_x * dim_kernel_y)
            {
                pOut = arm_nn_mat_mult_kernel_q7_q15_reordered(
                    wt, bufferA, ch_im_out, ch_im_in, bias_shift, out_shift, bias, pOut);
                /* counter reset */
                pBuffer = bufferA;
            }
        }
    }

    /* check if there is left-over for compute */
    if (pBuffer != bufferA)
    {
        const q7_t *pA = wt;
        for (i_ch_out = 0; i_ch_out < ch_im_out; i_ch_out++)
        {
            q31_t sum = ((q31_t)(bias[i_ch_out]) << bias_shift) + NN_ROUND(out_shift);
            const q15_t *pB = bufferA;
            /* basically each time it process 4 entries */
            uint16_t colCnt = ch_im_in * dim_kernel_x * dim_kernel_y >> 2;

            while (colCnt)
            {

                q31_t inA1, inA2;
                q31_t inB1, inB2;

                pA = read_and_pad_reordered(pA, &inA1, &inA2);

                inB1 = arm_nn_read_q15x2_ia(&pB);
                sum = __SMLAD(inA1, inB1, sum);
                inB2 = arm_nn_read_q15x2_ia(&pB);

                sum = __SMLAD(inA2, inB2, sum);

                colCnt--;
            }
            colCnt = ch_im_in * dim_kernel_y * dim_kernel_x & 0x3;
            while (colCnt)
            {
                q7_t inA1 = *pA++;
                q15_t inB1 = *pB++;
                sum += inA1 * inB1;
                colCnt--;
            }
            *pOut = (q7_t)__SSAT((sum >> out_shift), 8);
            pOut++;
        }
    }

#else
    (void)bufferA;
    /* Run the following code as reference implementation for Cortex-M0 and Cortex-M3 */
    int i, j, k, l, m, n;
    int conv_out;
    int in_row, in_col;

    if (ch_im_in % 4 != 0 || ch_im_out % 2 != 0 || dim_kernel_x != 1 || dim_kernel_y != 1 || padding_x != 0 ||
        padding_y != 0 || stride_x != 1 || stride_y != 1)
    {
        /* check if the input dimension meets the constraints */
        return ARM_MATH_SIZE_MISMATCH;
    }

    for (i = 0; i < ch_im_out; i++)
    {
        for (j = 0; j < dim_im_out_y; j++)
        {
            for (k = 0; k < dim_im_out_x; k++)
            {
                conv_out = ((q31_t)(bias[i]) << bias_shift) + NN_ROUND(out_shift);
                for (m = 0; m < dim_kernel_y; m++)
                {
                    for (n = 0; n < dim_kernel_x; n++)
                    {
                        in_row = stride_y * j + m - padding_y;
                        in_col = stride_x * k + n - padding_x;
                        if (in_row >= 0 && in_col >= 0 && in_row < dim_im_in_y && in_col < dim_im_in_x)
                        {
                            for (l = 0; l < ch_im_in; l++)
                            {
                                conv_out += Im_in[(in_row * dim_im_in_x + in_col) * ch_im_in + l] *
                                    wt[i * ch_im_in * dim_kernel_y * dim_kernel_x + (m * dim_kernel_y + n) * ch_im_in +
                                       l];
                            }
                        }
                    }
                }
                Im_out[i + (j * dim_im_out_x + k) * ch_im_out] = (q7_t)__SSAT((conv_out >> out_shift), 8);
            }
        }
    }

#endif /* ARM_MATH_DSP */

    /* Return to application */
    return ARM_MATH_SUCCESS;
}

/**
 * @} end of NNConv group
 */
