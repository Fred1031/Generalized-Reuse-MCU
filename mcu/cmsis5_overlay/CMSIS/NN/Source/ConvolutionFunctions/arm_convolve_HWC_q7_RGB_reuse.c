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
 * (generalized reuse patterns); based on CMSIS-NN arm_convolve_HWC_q7_RGB.c.
 */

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
 * @brief Q7 convolution function for RGB image
 * @param[in]       Im_in       pointer to input tensor
 * @param[in]       dim_im_in   input tensor dimention
 * @param[in]       ch_im_in    number of input tensor channels
 * @param[in]       wt          pointer to kernel weights
 * @param[in]       ch_im_out   number of filters, i.e., output tensor channels
 * @param[in]       dim_kernel  filter kernel size
 * @param[in]       padding     padding sizes
 * @param[in]       stride      convolution stride
 * @param[in]       bias        pointer to bias
 * @param[in]       bias_shift  amount of left-shift for bias
 * @param[in]       out_shift   amount of right-shift for output
 * @param[in,out]   Im_out      pointer to output tensor
 * @param[in]       dim_im_out  output tensor dimension
 * @param[in,out]   bufferA     pointer to buffer space for input
 * @param[in,out]   bufferB     pointer to buffer space for output
 * @param[in]       L           length of sub-vector
 * @param[in]       H           power for Number of cluster
 * @return     The function returns either
 * <code>ARM_MATH_SIZE_MISMATCH</code> or <code>ARM_MATH_SUCCESS</code> based on the outcome of size checking.
 *
 * @details
 *
 * <b>Buffer size:</b>
 *
 * bufferA size: 2*ch_im_in*dim_kernel*dim_kernel
 *
 * bufferB size: 0
 *
 * <b>Input dimension constraints:</b>
 *
 * ch_im_in equals 3
 *
 * This kernel is written exclusively for convolution with ch_im_in
 * equals 3. This applies on the first layer of CNNs which has input
 * image with RGB format.
 */

#define PRINT

static q7_t buf[32 * 32 * 3 * 7 * 7];

static q7_t proj_buf_reuse[(55*55)*LSH_H];
static uint16_t clusterID_buf_reuse[(55*55)*1];
static q15_t cnt_buf_reuse[LSH_2_to_H*1 + 16];
static uint16_t reverseID_buf_reuse[(LSH_2_to_H + 16) * 1];
static q7_t cen_buf_reuse[(LSH_2_to_H + 16) * LSH_L];
static q7_t tempRes_buf_reuse[(LSH_2_to_H + 16) * 256];

arm_status arm_convolve_HWC_q7_RGB_reuse(const q7_t *Im_in,
                                   const uint16_t dim_im_in,
                                   const uint16_t ch_im_in,
                                   const q7_t *wt,
                                   const uint16_t ch_im_out,
                                   const uint16_t dim_kernel,
                                   const uint16_t padding,
                                   const uint16_t stride,
                                   const q7_t *bias,
                                   const uint16_t bias_shift,
                                   const uint16_t out_shift,
                                   q7_t *Im_out,
                                   const uint16_t dim_im_out,
                                   const q7_t* LST_wt,
                                   const uint16_t L,
                                   const uint16_t H,
                                   q15_t *bufferA)
{
    /* Run the following code for Cortex-M4 and Cortex-M7 */
    int16_t i_out_y, i_out_x, i_ker_y, i_ker_x;

    /*
     *  Here we use bufferA as q15_t internally as computation are done with q15_t level
     *  im2col are done to output in q15_t format from q7_t input
     */

    const q7_t *pwt = wt;

    // check if number of input channels is 3
    if (ch_im_in != 3)
    {
    }

    // This part implements the partial im2col CONV function
    uint16_t n_sub = dim_kernel * dim_kernel * ch_im_in / L;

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
    for (int w_out = 0; w_out < dim_im_out; w_out ++) for (int h_out = 0; h_out < dim_im_out; h_out ++) {
		int h_in = h_out * stride - padding;
		int w_in = w_out * stride - padding;

		q7_t *im = Im_in + (h_in * dim_im_in + w_in) * ch_im_in;

		int kernel_height = dim_kernel, kernel_width = dim_kernel;

        #define FASTER
		#ifdef FASTER

        int matrix_offset = 0, matrix_id = 0;

        q7_t *tmp_data = data_row + (h_out * dim_im_in + w_out) * L;
		q7_t *tmp_im = im;

        for (int i = 0; i < kernel_height; i ++) {
			tmp_im = im + i * dim_im_in * channels;
			for (int j = 0; j < kernel_width; j ++) {

				int h = h_in + i;
				int w = w_in + j;

				for (int channel_in = 0; channel_in < ch_im_in; channel_in ++) {

                    /*
					data_row[((matrix_id * dim_im_in + h_out) * dim_im_in + w_out) * L + matrix_offset]
						=
                        */

                    *tmp_data = (h >= 0 && w >= 0 && h < dim_im_in && w < dim_im_in)
						? *tmp_im
						: 0;

					tmp_im ++;

                    matrix_offset ++;
                    tmp_data ++;

                    if (matrix_offset == L) {
                        matrix_offset = 0;
                        matrix_id ++;
                        tmp_data -= L;
                        tmp_data += dim_im_in * dim_im_in * L;
                    }
				}
			}
		}

        #else

        for (int i = 0; i < kernel_height; i ++)
			for (int j = 0; j < kernel_width; j ++) {

				int h = h_in + i;
				int w = w_in + j;

				for (int channel_in = 0; channel_in < ch_im_in; channel_in ++) {

					int row_offset = (i * kernel_width + j) * channels + channel_in;
					int matrix_offset = row_offset % L;
					int matrix_id = row_offset / L;

					data_row[((matrix_id * dim_im_in + h_out) * dim_im_in + w_out) * L + matrix_offset]
						= (h >= 0 && w >= 0 && h < dim_im_in && w < dim_im_in)
						? im[(i * dim_im_in + j) * channels + channel_in]
						: 0;

				}
			}
                #endif
	}

	 q7_t status;

#ifdef PROFILE
    uint32_t im2col_e = us_ticker_read();
#endif

	/*
	   im2row reconstructing done
	 */
#define DEBUG_ON
#undef DEBUG_ON

#ifdef DEBUG_ON
	printf("n_sub = %d\n", n_sub);
#endif
    for (int n = 0; n < n_sub; n++){

#ifdef PROFILE
        uint32_t sub_s = us_ticker_read();
#endif
		arm_memset_q7((q7_t *)proj_buf_reuse, 0, 32 * 32 * LSH_H * sizeof(q7_t));
        arm_memset_q7((q7_t *)cnt_buf_reuse, 0, (LSH_2_to_H + 16) * sizeof(q15_t));
        arm_memset_q7((q7_t *)reverseID_buf_reuse, 0, (LSH_2_to_H + 16) * sizeof(q15_t));
		arm_memset_q7((q7_t *)cen_buf_reuse, 0, (LSH_2_to_H + 16) * LSH_L * sizeof(q7_t));

		arm_memset_q7((q7_t *)tempRes_buf_reuse, 0, (LSH_2_to_H + 16) * ch_im_out * sizeof(q7_t));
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

    #ifndef CMSIS_PROJ
        arm_matrix_instance_q7 w;
        arm_matrix_instance_q7 im2col;
        arm_matrix_instance_q7 fp;
        arm_mat_init_q7(&w, LSH_L, LSH_H, (q7_t *)LST_wt);
        arm_mat_init_q7(&im2col, dim_im_in * dim_im_in, LSH_L, (q7_t *)sub_im2col_buf);
        arm_mat_init_q7(&fp, dim_im_in * dim_im_in, LSH_H, (q7_t *)proj_buf_reuse);
        arm_mat_mult_q7(&im2col, &w, &fp, &status);
    #else

        q15_t *pBuffer = bufferA;
        q7_t *projection_out = proj_buf_reuse;
        for (int out_x = 0; out_x < dim_im_in * dim_im_in; out_x ++) {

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
                    LST_wt, bufferA, LSH_H, LSH_L, bias_shift, out_shift, bias, projection_out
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
        for (int i = 0; i < dim_im_out*dim_im_out; i++){
            uint16_t id = 0;
            for (int j = 0; j < LSH_H; j++){
                if (proj_buf_reuse[i*LSH_H+j] > 0) id |= (1 << j);
            }
            clusterID_buf_reuse[i] = id;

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
        uint16_t* cid = clusterID_buf_reuse;
        q15_t* cnt = cnt_buf_reuse;
        q7_t* in2 = cen_buf_reuse;
        q15_t num = 0;

        q15_t stack_pointer = 0;
		q7_t *centroid_pointer = cen_buf_reuse;

        for (int i = 0; i < dim_im_out * dim_im_out; i ++) {

            /* initial sub_im2col */
            q7_t  *vector_pointer = sub_im2col_buf + (i * LSH_L);
            uint16_t cluster_id = clusterID_buf_reuse[i];

            /* reverse index */
            uint16_t reverse_id = reverseID_buf_reuse[cluster_id];

            /* two stacks */

            if (!reverse_id) {
                arm_add_q7(vector_pointer, centroid_pointer, centroid_pointer, LSH_L);
				cnt_buf_reuse[stack_pointer] = cluster_id;
                reverseID_buf_reuse[cluster_id] = stack_pointer;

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
        arm_mat_init_q7(&cen_mat, num, LSH_L, (q7_t *)cen_buf_reuse);
        arm_matrix_instance_q7 tempRes_mat;
        arm_mat_init_q7(&tempRes_mat, num, ch_im_out, (q7_t *)tempRes_buf_reuse);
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
        cid = clusterID_buf_reuse;
        q7_t* pOut = Im_out;
		for (int i = 0; i < dim_im_out * dim_im_out; i ++) {
			q7_t *tmp_result = tempRes_buf_reuse;
		 	uint16_t cluster_id = clusterID_buf_reuse[i];
			uint16_t reverse_id = reverseID_buf_reuse[cluster_id];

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
    printf("Reuse All %.2f ms\n", all_d);
    #endif

    return (ARM_MATH_SUCCESS);

    return (ARM_MATH_SUCCESS);
}

/**
 * @} end of NNConv group
 */
