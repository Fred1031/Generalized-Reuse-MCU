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
#include <stdio.h>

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
 * @param[in]   L     length of sub-vector
 * @param[in]   H     power for Number of cluster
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
#define PROFILE

q7_t sub_im2col_buf[(32*32)*3*5*5];
q7_t proj_buf[(32*32)*LSH_H*2];
uint16_t clusterID_buf[(32*32)*1];
q15_t cnt_buf[LSH_2_to_H*1];
q15_t reverseID_buf[LSH_2_to_H*1];
q7_t cen_buf[MAX_NUM_OF_CENTROIDS*LSH_L];
q7_t tempRes_buf[MAX_NUM_OF_CENTROIDS*32];

q7_t wt_buf[75*32]; // for LAYOUT_TYPE = 1 (horizontal reuse)

q15_t bufferA[3200];

arm_status arm_convolve_HWC_q7_RGB_cluster_layout_1(const q7_t *Im_in,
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
                                   uint16_t L,
                                   const uint16_t H);

arm_status arm_convolve_HWC_q7_RGB_cluster(const q7_t *Im_in,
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
                                   uint16_t L,
                                   const uint16_t H)
{

    if (LAYOUT_TYPE == 1) {
        arm_convolve_HWC_q7_RGB_cluster_layout_1(Im_in, dim_im_in, ch_im_in, wt, ch_im_out, dim_kernel, padding, stride, bias, bias_shift, out_shift, Im_out, dim_im_out, LST_wt, L, H);
        return (ARM_MATH_SUCCESS);
    }
    /* Run the following code for Cortex-M4 and Cortex-M7 */
    int16_t i_out_y, i_out_x, i_ker_y, i_ker_x;

    /*
     *  Here we use bufferA as q15_t internally as computation are done with q15_t level
     *  im2col are done to output in q15_t format from q7_t input
     */

    q7_t *pBuffer = sub_im2col_buf;
    const q7_t *pwt = wt;

    // check if number of input channels is 3
    if (ch_im_in != 3)
    {
    }

    uint32_t all_s = us_ticker_read();
    float all_d = 0;
    #ifdef PROFILE
    float sub_d = 0;
    float slice_d = 0;
    float proj_d = 0;
    float transID_d = 0;
    float centroid_d = 0;
    float tempRs_d = 0;
    float recover_d = 0;
    #endif
    float in_slice_d = 0;
    uint32_t slice_cnt = 0;
    float mat_mult_d = 0;
    uint32_t mat_mult_cnt = 0;

    /* im2col
     * Also split it into sub matrices.
     */

    q7_t *data_row = pBuffer;

#ifdef PROFILE
    uint32_t im2col_s = us_ticker_read();
#endif

	int channels = ch_im_in;
#if LAYOUT_TYPE == 20 || LAYOUT_TYPE == 22
    for (int h_out = 0; h_out < dim_im_out; h_out ++) for (int w_out = 0; w_out < dim_im_out; w_out ++) {
#else
    for (int w_out = 0; w_out < dim_im_out; w_out ++) for (int h_out = 0; h_out < dim_im_out; h_out ++) {
#endif
		int h_in = h_out * stride - padding;
		int w_in = w_out * stride - padding;

		q7_t *im = Im_in + (h_in * dim_im_in + w_in) * ch_im_in;

		int kernel_height = dim_kernel, kernel_width = dim_kernel;

        #define FASTER
		#ifdef FASTER

        int matrix_offset = 0, matrix_id = 0;

        q7_t *tmp_data = data_row + (h_out * dim_im_in + w_out) * L;
		q7_t *tmp_im = im;

        if (LAYOUT_TYPE == 2 || LAYOUT_TYPE == 4 || LAYOUT_TYPE == 22) {

            if (LAYOUT_TYPE == 4)
                L = LSH_L / 2;

            for (int i = 0; i < kernel_height; i ++) {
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

        } else if (LAYOUT_TYPE == 0 || LAYOUT_TYPE == 3 || LAYOUT_TYPE == 20) {

            if (LAYOUT_TYPE == 3)
                L = LSH_L / 2;

            for (int channel_in = 0; channel_in < ch_im_in; channel_in ++) {
                tmp_im = im + channel_in;
                for (int i = 0; i < kernel_height; i ++) {
                    for (int j = 0; j < kernel_width; j ++) {

                        int h = h_in + i;
                        int w = w_in + j;

                        *tmp_data = (h >= 0 && w >= 0 && h < dim_im_in && w < dim_im_in)
                            ? *tmp_im
                            : 0;

                        tmp_im += ch_im_in;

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

        }

        #else

        for (int i = 0; i < kernel_height; i ++)
			for (int j = 0; j < kernel_width; j ++) {

				int h = h_in + i;
				int w = w_in + j;

				for (int channel_in = 0; channel_in < ch_im_in; channel_in ++) {

                    int row_offset;

                    if (LAYOUT_TYPE == 2) {
					    row_offset = (i * kernel_width + j) * channels + channel_in;
                    } else if (LAYOUT_TYPE == 0) {
                        row_offset = (channel_in * kernel_height + i) * kernel_width + j;
                    } else if (LAYOUT_TYPE == 4) {
                        /* data layout: tK2C
                         * index  - (i, j, channel_in)
                         * stride - (kernel_width * channels, channels, 1)
                         * the L in implementation is actually LSH_L / 2 with LSH_L being the logical L
                         */
                        row_offset = (i * kernel_width + j) * channels + channel_in;
                        L = LSH_L / 2;
                    } else if (LAYOUT_TYPE == 20) {
					    row_offset = (i * kernel_width + j) * channels + channel_in;
                    }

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
#ifdef PROFILE
    uint32_t im2col_e = us_ticker_read();
#endif

    #ifdef DEBUG0
    for (int i = 0; i < 8*8*32*5*5; i ++)
        fprintf(stderr, "%d ", data_row[i]);
    #endif

    uint16_t n_sub = dim_kernel * dim_kernel * ch_im_in / L;

    for (int n = 0; n < n_sub; n++){
        #ifdef DUBUG
        fprintf(stderr, "-------- sub matrices id : [ %d ]\n", n);
        #endif

        #ifdef PROFILE
        uint32_t sub_s = us_ticker_read();
        #endif
        arm_memset_q7(cnt_buf, (q15_t)0, LSH_2_to_H * sizeof(q15_t));
        arm_memset_q7(reverseID_buf, (q15_t)0, LSH_2_to_H * sizeof(q15_t));

        #ifdef PROFILE
        uint32_t slice_s = us_ticker_read();
        #endif

        #ifdef PROFILE
        uint32_t slice_e = us_ticker_read();
        slice_d += (float)(slice_e-slice_s)/1000;
        uint32_t proj_s = us_ticker_read();
        // deep-reuse pre-processing
        #endif

        q7_t *sub_im2col = data_row + n * dim_im_out * dim_im_out * L;

        q7_t status;

    #define CMSIS_PROJ
    #ifndef CMSIS_PROJ
        arm_matrix_instance_q7 w;
        arm_matrix_instance_q7 im2col;
        arm_matrix_instance_q7 fp;
        arm_mat_init_q7(&w, LSH_L, LSH_H, (q7_t *)LST_wt);

        arm_mat_init_q7(&im2col, dim_im_in * dim_im_in, LSH_L, (q7_t *)sub_im2col);
        arm_mat_init_q7(&fp, dim_im_in * dim_im_in, LSH_H, (q7_t *)proj_buf);
        arm_mat_mult_q7(&im2col, &w, &fp, &status);
    #else

        q15_t *pBuffer = bufferA;
        q7_t *projection_out = proj_buf;
        for (int out_x = 0; out_x < LSH_H; out_x ++) {

#ifdef AGGRESIVE
            for (int out_y = 0; out_y < LSH_L / 4 + 1; out_y ++ ){
                const q7_t *pPixel = LST_wt + out_x * LSH_L + out_y * 4;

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
                    sub_im2col_buf, bufferA, dim_im_in * dim_im_in / TILE_FACTOR, LSH_L, 0, 0, bias, projection_out
                );
                /* counter reset */
                pBuffer = bufferA;
            }
        }

#else
            uint32_t in_slice_s = us_ticker_read();slice_cnt++;
            for (int out_y = 0; out_y < (LSH_L - 1) / 3 + 1; out_y ++ ){
                const q7_t *pPixel = LST_wt + (out_x * LSH_L / 3 + out_y) * 3;

                #ifdef DEBUG
                if (out_x == 1023)
                    fprintf(stderr, "out_y = %d\n", out_y);
                #endif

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
            pBuffer -= ((LSH_L - 1) / 3 + 1) * 3 - LSH_L;
                #ifdef DEBUG
                if (out_x == 1023) {
                    fprintf(stderr, "here = %d\n", 1);
                    break;
                }
                #endif

            uint32_t in_slice_e = us_ticker_read();
            in_slice_d += (float)(in_slice_e-in_slice_s)/1000;
            if (pBuffer == bufferA + 2 * LSH_L) {
                uint32_t mat_mult_s = us_ticker_read();
                projection_out = arm_nn_mat_mult_kernel_q7_q15(
                    sub_im2col, bufferA, dim_im_in * dim_im_in, LSH_L, bias_shift, out_shift, bias, projection_out
                );
                /* counter reset */
                pBuffer = bufferA;
                uint32_t mat_mult_e = us_ticker_read();
                mat_mult_d += (float)(mat_mult_e-mat_mult_s)/1000;
            }
                #ifdef DEBUG
                if (out_x == 1023)
                    fprintf(stderr, "here = %d\n", 1);
                    if (reverseID_buf[0]) {
                fprintf(stderr, "This is in out_x = %d\n", out_x);
        fprintf(stderr, "\n reverse id : \n"); for (int i = 0; i < LSH_2_to_H; i ++) { fprintf(stderr, "%d ", reverseID_buf[i]); }
            }
                #endif

        }
    #endif

    #endif

        #ifdef DEBUG0
        for (int i = 0; i < 32*32*15; i ++)
            fprintf(stdout, "%d ", proj_buf[i]);
        #endif

        #ifdef DUBUG
        fprintf(stderr, "projection finished\n");
        #endif

        #ifdef PROFILE
        uint32_t proj_e = us_ticker_read();
        proj_d += (float)(proj_e-proj_s)/1000;
        uint32_t transID_s = us_ticker_read();
        #endif
        for (int i = 0; i < dim_im_out * dim_im_out; i++){
            uint16_t id = 0;
            for (int j = 0; j < LSH_H; j++){
                if (proj_buf[i*LSH_H+j] > 0) id |= (1 << j);
            }
            clusterID_buf[i] = id;
        }

        #ifdef DUBUG
        fprintf(stderr, "trans finished\n");
        #endif

        #ifdef PROFILE
        uint32_t transID_e = us_ticker_read();
        transID_d += (float)(transID_e-transID_s)/1000;
        #endif
        /* count average vector as centroid */
        #ifdef PROFILE
        uint32_t centroid_s = us_ticker_read();
        #endif
        /* count first met vector as centroid */

        /* count first met vector as centroid */
        uint16_t* cid = clusterID_buf;
        q15_t* cnt = cnt_buf;
        q7_t* in2 = cen_buf;
        q15_t num = 0;

        q15_t stack_pointer = 0;
		q7_t *centroid_pointer = cen_buf;

        for (int i = 0; i < dim_im_out * dim_im_out; i ++) {

            /* initial sub_im2col */
            q7_t  *vector_pointer = sub_im2col + (i * LSH_L);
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

        #ifdef DEBUG
        fprintf(stderr, "cluster id : \n");
        for (int i = 0; i < 100; i ++) { fprintf(stderr, "%d ", clusterID_buf[i]); }
        fprintf(stderr, "\n reverse id : \n");
        for (int i = 0; i < LSH_2_to_H; i ++) { fprintf(stderr, "%d ", reverseID_buf[i]); }
        fprintf(stderr, "\n");
        #endif

        #ifdef PROFILE
        uint32_t centroid_e = us_ticker_read();
        centroid_d += (float)(centroid_e-centroid_s)/1000;

        uint32_t tempRs_s = us_ticker_read();
        #endif

        #ifdef DUBUG
        fprintf(stderr, "centoid finished\n");
        #endif

        // centroid matrix times the weight sub-matrix
    #define CMSIS_MM
    #ifndef CMSIS_MM
        arm_matrix_instance_q7 wt_p;
        arm_mat_init_q7(&wt_p, LSH_L, ch_im_out, pwt+(32*n*LSH_L));
        arm_matrix_instance_q7 cen_mat;
        arm_mat_init_q7(&cen_mat, num, LSH_L, (q7_t *)cen_buf);
        arm_matrix_instance_q7 tempRes_mat;
        arm_mat_init_q7(&tempRes_mat, num, ch_im_out, (q7_t *)tempRes_buf);
        arm_mat_mult_q7(&cen_mat, &wt_p, &tempRes_mat, &status);
    #else

        pBuffer = bufferA;
        q7_t *centroid_mm_out = tempRes_buf;
        #ifdef DUBUG
        printf("num = %d\n", num);
        #endif
        mat_mult_cnt += num;
        for (int out_x = 0; out_x < num; out_x ++) {

#ifdef AGGRESIVE
            for (int out_y = 0; out_y < LSH_L / 4 + 1; out_y ++ ){
                const q7_t *pPixel = LST_wt + out_x * LSH_L + out_y * 4;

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
                    sub_im2col_buf, bufferA, dim_im_in * dim_im_in, LSH_L, 0, 0, bias, projection_out
                );
                /* counter reset */
                pBuffer = bufferA;
            }
        }

#else
            uint32_t in_slice_s = us_ticker_read();slice_cnt++;
            for (int out_y = 0; out_y < (LSH_L-1) / 3 + 1; out_y ++ ){
                const q7_t *pPixel = cen_buf + (out_x * LSH_L / 3 + out_y) * 3;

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
            pBuffer -= ((LSH_L - 1) / 3 + 1) * 3 - LSH_L;

            uint32_t in_slice_e = us_ticker_read();
            in_slice_d += (float)(in_slice_e-in_slice_s)/1000;
            if (pBuffer == bufferA + 2 * L) {
                uint32_t mat_mult_s = us_ticker_read();
                centroid_mm_out = arm_nn_mat_mult_kernel_q7_q15(
                    pwt+(ch_im_out * n * L), bufferA, ch_im_out, L, bias_shift, out_shift, bias,centroid_mm_out
                );
                /* counter reset */
                pBuffer = bufferA;
                uint32_t mat_mult_e = us_ticker_read();
                mat_mult_d += (float)(mat_mult_e-mat_mult_s)/1000;
            }
                #ifdef DEBUG
                if (out_x == 1023)
                    fprintf(stderr, "here = %d\n", 1);
                    if (reverseID_buf[0]) {
                fprintf(stderr, "This is in out_x = %d\n", out_x);
        fprintf(stderr, "\n reverse id : \n"); for (int i = 0; i < LSH_2_to_H; i ++) { fprintf(stderr, "%d ", reverseID_buf[i]); }
            }
                #endif

        }
    #endif
    #endif

        #ifdef PROFILE
        uint32_t tempRs_e = us_ticker_read();
        tempRs_d += (float)(tempRs_e-tempRs_s)/1000;

        uint32_t recover_s = us_ticker_read();
        #endif

        #ifdef DUBUG
        fprintf(stderr, "centoid MM finished\n");
        #endif

       cid = clusterID_buf;
      q7_t* pOut = Im_out;
       for (int i = 0; i < dim_im_out * dim_im_out; i ++) {
			q7_t *tmp_result = tempRes_buf;
		 	uint16_t cluster_id = clusterID_buf[i];
            #ifdef DEBUG
				fprintf(stderr, "cluster %d\n", cluster_id);
            #endif
			uint16_t reverse_id = reverseID_buf[cluster_id];
            #ifdef DEBUG
				fprintf(stderr, "reverse %d\n", reverse_id);
            #endif

#ifdef DEBUG
			if (i == 0) {
				fprintf(stderr, "pOut [1] = \n");
				for (int j = 0; j < ch_im_out; j ++)
					fprintf(stderr, "%d ", pOut[j]);
				fprintf(stderr, "\n");
			}
#endif

			tmp_result += reverse_id * ch_im_out;
			arm_add_q7(tmp_result, pOut, pOut, ch_im_out);

#ifdef DEBUG
			if (i == 0) {
				fprintf(stderr, "pOut [1] = \n");
				for (int j = 0; j < ch_im_out; j ++)
					fprintf(stderr, "%d ", pOut[j]);
				puts("");
			}
#endif

			pOut += ch_im_out;
		}
        #ifdef PROFILE
        uint32_t recover_e = us_ticker_read();
        recover_d += (float)(recover_e-recover_s)/1000;
        #endif

        pBuffer = sub_im2col_buf;
        #ifdef PROFILE
        uint32_t sub_e = us_ticker_read();
        sub_d += (float)(sub_e-sub_s)/1000;
        #endif

        #ifdef DUBUG
        fprintf(stderr, "Reconstruction finished\n");
        #endif
    }

    #ifdef DUBUG
        fprintf(stderr, "Conv 1 finished\n");
    #endif

    uint32_t all_e = us_ticker_read();
    all_d = (float)(all_e-all_s)/1000;

    #ifdef DUBUG
        fprintf(stderr, "Conv 1 finished\n");
        fprintf(stderr, "%f\n", all_d);
    #endif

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

    printf("All %.2f ms; slice : (%.2f ms, %d) ; Two-row mat_mult: (%.2f ms, %d);\r\n \n [ H = %d ] latency (ms) | number of centroids : \n \n %.2f %d\r\n \n",
            all_d,
            in_slice_d/slice_cnt,
            slice_cnt,
            mat_mult_d/mat_mult_cnt,
            mat_mult_cnt,
            LSH_H, all_d, mat_mult_cnt
    );

#ifdef PRINT
    printf("Cluster All %.2f ms\n", all_d);
#endif

    #ifdef DUBUG
        fprintf(stderr, "Conv 1 finished\n");
    #endif

    return (ARM_MATH_SUCCESS);
}

// LAYOUT_TYPE 1: horizontal reuse (paper Sec. 3.4); the weight rows of the vectors in one cluster are summed
arm_status arm_convolve_HWC_q7_RGB_cluster_layout_1(const q7_t *Im_in,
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
                                   uint16_t L,
                                   const uint16_t H)
{
    /* Run the following code for Cortex-M4 and Cortex-M7 */
    int16_t i_out_y, i_out_x, i_ker_y, i_ker_x;

    /*
     *  Here we use bufferA as q15_t internally as computation are done with q15_t level
     *  im2col are done to output in q15_t format from q7_t input
     */

    q7_t *pBuffer = sub_im2col_buf;
    const q7_t *pwt = wt;

    // check if number of input channels is 3
    if (ch_im_in != 3)
    {
    }
    // This part implements the partial im2col CONV function

    uint32_t all_s = us_ticker_read();
    float all_d = 0;
    #ifdef PROFILE
    float sub_d = 0;
    float slice_d = 0;
    float proj_d = 0;
    float transID_d = 0;
    float centroid_d = 0;
    float tempRs_d = 0;
    float recover_d = 0;
    #endif
    float in_slice_d = 0;
    uint32_t slice_cnt = 0;
    float mat_mult_d = 0;
    uint32_t mat_mult_cnt = 0;

    /* im2col
     * Also split it into sub matrices.
     */

    q7_t *data_row = pBuffer;

#ifdef PROFILE
    uint32_t im2col_s = us_ticker_read();
#endif

	int channels = ch_im_in;
    for (int w_out = 0; w_out < dim_im_out; w_out ++) for (int h_out = 0; h_out < dim_im_out; h_out ++) {
		int h_in = h_out * stride - padding;
		int w_in = w_out * stride - padding;

		q7_t *im = Im_in + (h_in * dim_im_in + w_in) * ch_im_in;

		int kernel_height = dim_kernel, kernel_width = dim_kernel;

		#ifdef FASTER1

        int matrix_offset = 0, matrix_id = 0;

        q7_t *tmp_data = data_row + (h_out * dim_im_in + w_out) * L;
		q7_t *tmp_im = im;

        if (LAYOUT_TYPE == 2 || LAYOUT_TYPE == 4) {

            if (LAYOUT_TYPE == 4)
                L = LSH_L / 2;

            for (int i = 0; i < kernel_height; i ++) {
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

        } else if (LAYOUT_TYPE == 0 || LAYOUT_TYPE == 3) {

            if (LAYOUT_TYPE == 3)
                L = LSH_L / 2;

            for (int channel_in = 0; channel_in < ch_im_in; channel_in ++) {
                tmp_im = im + channel_in;
                for (int i = 0; i < kernel_height; i ++) {
                    for (int j = 0; j < kernel_width; j ++) {

                        int h = h_in + i;
                        int w = w_in + j;

                        *tmp_data = (h >= 0 && w >= 0 && h < dim_im_in && w < dim_im_in)
                            ? *tmp_im
                            : 0;

                        tmp_im += ch_im_in;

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

        }

        #else

        for (int i = 0; i < kernel_height; i ++)
			for (int j = 0; j < kernel_width; j ++) {

				int h = h_in + i;
				int w = w_in + j;

				for (int channel_in = 0; channel_in < ch_im_in; channel_in ++) {

                    int row_offset;

                    if (LAYOUT_TYPE == 2) {
					    row_offset = (i * kernel_width + j) * channels + channel_in;
                    } else if (LAYOUT_TYPE == 0) {
                        row_offset = (channel_in * kernel_height + i) * kernel_width + j;
                    } else if (LAYOUT_TYPE == 4) {
                        /* data layout: tK2C
                         * index  - (i, j, channel_in)
                         * stride - (kernel_width * channels, channels, 1)
                         * the L in implementation is actually LSH_L / 2 with LSH_L being the logical L
                         */
                        row_offset = (i * kernel_width + j) * channels + channel_in;
                        L = LSH_L / 2;
                    }

					row_offset = (i * kernel_width + j) * channels + channel_in;

					int matrix_offset = (h_out * dim_im_out + w_out) % L;
					int matrix_id = (h_out * dim_im_out + w_out) / L;

                    data_row[((matrix_id * kernel_width * kernel_height * ch_im_in + row_offset) * L + matrix_offset)]
						= (h >= 0 && w >= 0 && h < dim_im_in && w < dim_im_in)
						? im[(i * dim_im_in + j) * channels + channel_in]
						: 0;

				}
			}
        #endif
	}
#ifdef PROFILE
    uint32_t im2col_e = us_ticker_read();
#endif

    #ifdef DEBUG
    for (int j = 0; j < 64; j ++){
    for (int i = 0; i < 144; i ++)
        printf("%d ", data_row[j * 144 + i]);
    puts("");
    }
    #endif

    uint16_t n_sub = dim_im_in * dim_im_in / L;

    for (int n = 0; n < n_sub; n++){
        #ifdef DUBUG
        fprintf(stderr, "-------- sub matrices id : [ %d ]\n", n);
        #endif

        #ifdef PROFILE
        uint32_t sub_s = us_ticker_read();
        #endif
        arm_memset_q7(cnt_buf, (q15_t)0, LSH_2_to_H * sizeof(q15_t));
        arm_memset_q7(reverseID_buf, (q15_t)0, LSH_2_to_H * sizeof(q15_t));

        #ifdef PROFILE
        uint32_t slice_s = us_ticker_read();
        #endif

        #ifdef PROFILE
        uint32_t slice_e = us_ticker_read();
        slice_d += (float)(slice_e-slice_s)/1000;
        uint32_t proj_s = us_ticker_read();
        // deep-reuse pre-processing
        #endif

        q7_t *sub_im2col = data_row + n * ch_im_in * dim_kernel * dim_kernel * L;

        q7_t status;

    #define CMSIS_PROJ
    #ifndef CMSIS_PROJ
        arm_matrix_instance_q7 w;
        arm_matrix_instance_q7 im2col;
        arm_matrix_instance_q7 fp;
        arm_mat_init_q7(&w, LSH_L, LSH_H, (q7_t *)LST_wt);

        arm_mat_init_q7(&im2col, dim_im_in * dim_im_in, LSH_L, (q7_t *)sub_im2col);
        arm_mat_init_q7(&fp, dim_im_in * dim_im_in, LSH_H, (q7_t *)proj_buf);
        arm_mat_mult_q7(&im2col, &w, &fp, &status);
    #else

        q15_t *pBuffer = bufferA;
        q7_t *projection_out = proj_buf;
        for (int out_x = 0; out_x < LSH_H; out_x ++) {

            uint32_t in_slice_s = us_ticker_read();slice_cnt++;
            for (int out_y = 0; out_y < (LSH_L - 1) / 3 + 1; out_y ++ ){
                const q7_t *pPixel = LST_wt + (out_x * LSH_L / 3 + out_y) * 3;

                #ifdef DEBUG
                if (out_x == 1023)
                    fprintf(stderr, "out_y = %d\n", out_y);
                #endif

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
            pBuffer -= ((LSH_L - 1) / 3 + 1) * 3 - LSH_L;
                #ifdef DEBUG
                if (out_x == 1023) {
                    fprintf(stderr, "here = %d\n", 1);
                    break;
                }
                #endif

            uint32_t in_slice_e = us_ticker_read();
            in_slice_d += (float)(in_slice_e-in_slice_s)/1000;
            if (pBuffer == bufferA + 2 * LSH_L) {
                uint32_t mat_mult_s = us_ticker_read();
                projection_out = arm_nn_mat_mult_kernel_q7_q15(
                    sub_im2col, bufferA, dim_kernel * dim_kernel * ch_im_in, LSH_L, bias_shift, out_shift, bias, projection_out
                );
                /* counter reset */
                pBuffer = bufferA;
                uint32_t mat_mult_e = us_ticker_read();
                mat_mult_d += (float)(mat_mult_e-mat_mult_s)/1000;
            }
                #ifdef DEBUG
                if (out_x == 1023)
                    fprintf(stderr, "here = %d\n", 1);
                    if (reverseID_buf[0]) {
                fprintf(stderr, "This is in out_x = %d\n", out_x);
        fprintf(stderr, "\n reverse id : \n"); for (int i = 0; i < LSH_2_to_H; i ++) { fprintf(stderr, "%d ", reverseID_buf[i]); }
            }
                #endif

        }
    #endif

        #ifdef DEBUG0
        for (int i = 0; i < 32*32*15; i ++)
            fprintf(stdout, "%d ", proj_buf[i]);
        #endif

        #ifdef DUBUG
        fprintf(stderr, "projection finished\n");
        #endif

        #ifdef PROFILE
        uint32_t proj_e = us_ticker_read();
        proj_d += (float)(proj_e-proj_s)/1000;
        uint32_t transID_s = us_ticker_read();
        #endif
        for (int i = 0; i < ch_im_in * dim_kernel * dim_kernel; i++){
            uint16_t id = 0;
            for (int j = 0; j < LSH_H; j++){
                if (proj_buf[i*LSH_H+j] > 0) id |= (1 << j);
            }
            clusterID_buf[i] = id;
        }

        #ifdef DUBUG
        fprintf(stderr, "trans finished\n");
        #endif

        #ifdef PROFILE
        uint32_t transID_e = us_ticker_read();
        transID_d += (float)(transID_e-transID_s)/1000;
        #endif
        /* count average vector as centroid */
        #ifdef PROFILE
        uint32_t centroid_s = us_ticker_read();
        #endif
        /* count first met vector as centroid */

        /* count first met vector as centroid */
        uint16_t* cid = clusterID_buf;
        q15_t* cnt = cnt_buf;
        q7_t* in2 = cen_buf;
        q15_t num = 0;

        q15_t stack_pointer = 0;
		q7_t *centroid_pointer = cen_buf;
        q7_t* wt_buf_pointer = wt_buf;

        for (int i = 0; i < dim_kernel * dim_kernel * ch_im_in; i ++) {

            /* initial sub_im2col */
            q7_t  *vector_pointer = sub_im2col + (i * LSH_L);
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

                /* Reduce the weight matrix accordingly
                 */
                q7_t* wt_pointer = wt + i * ch_im_out;
                for (int j = 0; j < ch_im_out; j ++) {
                    *wt_buf = *wt_pointer;
                    wt_pointer ++;
                    wt_buf_pointer ++;
                }
            } else {
                /* Reduce the weight matrix accordingly
                */
                arm_add_q7(wt_buf, wt + i*ch_im_out, wt_buf, ch_im_out);
            }

        }

        num = stack_pointer;

        #ifdef DEBUG
        fprintf(stderr, "cluster id : \n");
        for (int i = 0; i < 100; i ++) { fprintf(stderr, "%d ", clusterID_buf[i]); }
        fprintf(stderr, "\n reverse id : \n");
        for (int i = 0; i < LSH_2_to_H; i ++) { fprintf(stderr, "%d ", reverseID_buf[i]); }
        fprintf(stderr, "\n");
        #endif

        #ifdef PROFILE
        uint32_t centroid_e = us_ticker_read();
        centroid_d += (float)(centroid_e-centroid_s)/1000;

        uint32_t tempRs_s = us_ticker_read();
        #endif

        #ifdef DUBUG
        fprintf(stderr, "centoid finished\n");
        #endif

        // centroid matrix times the weight sub-matrix
    #define CMSIS_MM
    #ifndef CMSIS_MM
        arm_matrix_instance_q7 wt_p;
        arm_mat_init_q7(&wt_p, LSH_L, ch_im_out, pwt+(32*n*LSH_L));
        arm_matrix_instance_q7 cen_mat;
        arm_mat_init_q7(&cen_mat, num, LSH_L, (q7_t *)cen_buf);
        arm_matrix_instance_q7 tempRes_mat;
        arm_mat_init_q7(&tempRes_mat, num, ch_im_out, (q7_t *)tempRes_buf);
        arm_mat_mult_q7(&cen_mat, &wt_p, &tempRes_mat, &status);
    #else

        pBuffer = bufferA;
        q7_t *centroid_mm_out = tempRes_buf;
        mat_mult_cnt+= num;

        for (int centroid_x = 0; centroid_x < LSH_L; centroid_x ++) {
            for (int centroid_y = 0; centroid_y < num; centroid_y ++) {
                /*
                 * centoids shape(L, num)
                 * index  - (x, y)
                 * stride - (num, 1)
                 */
                bufferA[centroid_x * num + centroid_y] = cen_buf[centroid_y * LSH_L + centroid_x];
            }
        }
        for (int idx = 0; idx < LSH_L * num; idx ++)
            cen_buf[idx] = bufferA[idx];

        for (int out_x = 0; out_x < L; out_x ++) {

            uint32_t in_slice_s = us_ticker_read();slice_cnt++;
            for (int out_y = 0; out_y < (num-1) / 3 + 1; out_y ++ ){
                const q7_t *pPixel = cen_buf + (out_x * num / 3 + out_y) * 3;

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
            pBuffer -= ((num - 1) / 3 + 1) * 3 - num;

            uint32_t in_slice_e = us_ticker_read();
            in_slice_d += (float)(in_slice_e-in_slice_s)/1000;
            if (pBuffer == bufferA + 2 * num) {
                uint32_t mat_mult_s = us_ticker_read();
                centroid_mm_out = arm_nn_mat_mult_kernel_q7_q15(
                    wt_buf, bufferA, ch_im_out, num, bias_shift, out_shift, bias,centroid_mm_out
                );
                /* counter reset */
                pBuffer = bufferA;
                uint32_t mat_mult_e = us_ticker_read();
                mat_mult_d += (float)(mat_mult_e-mat_mult_s)/1000;
            }
                #ifdef DEBUG
                if (out_x == 1023)
                    fprintf(stderr, "here = %d\n", 1);
                    if (reverseID_buf[0]) {
                fprintf(stderr, "This is in out_x = %d\n", out_x);
        fprintf(stderr, "\n reverse id : \n"); for (int i = 0; i < LSH_2_to_H; i ++) { fprintf(stderr, "%d ", reverseID_buf[i]); }
            }
                #endif

        }
    #endif

        #ifdef PROFILE
        uint32_t tempRs_e = us_ticker_read();
        tempRs_d += (float)(tempRs_e-tempRs_s)/1000;

        uint32_t recover_s = us_ticker_read();
        #endif

        #ifdef DUBUG
        fprintf(stderr, "centoid MM finished\n");
        #endif

        cid = clusterID_buf;
        q7_t* pOut = Im_out;
	    q7_t *tmp_result = tempRes_buf;
        for (int i = 0; i < L; i ++) {
		 	uint16_t cluster_id = clusterID_buf[i];
            #ifdef DEBUG
				fprintf(stderr, "cluster %d\n", cluster_id);
            #endif
			uint16_t reverse_id = reverseID_buf[cluster_id];
            #ifdef DEBUG
				fprintf(stderr, "reverse %d\n", reverse_id);
            #endif

#ifdef DEBUG
			if (i == 0) {
				fprintf(stderr, "pOut [1] = \n");
				for (int j = 0; j < ch_im_out; j ++)
					fprintf(stderr, "%d ", pOut[j]);
				fprintf(stderr, "\n");
			}
#endif

			arm_add_q7(tmp_result, pOut, pOut, ch_im_out);
            tmp_result += ch_im_out;

#ifdef DEBUG
			if (i == 0) {
				fprintf(stderr, "pOut [1] = \n");
				for (int j = 0; j < ch_im_out; j ++)
					fprintf(stderr, "%d ", pOut[j]);
				puts("");
			}
#endif

			pOut += ch_im_out;
		}
        #ifdef PROFILE
        uint32_t recover_e = us_ticker_read();
        recover_d += (float)(recover_e-recover_s)/1000;
        #endif

        pBuffer = sub_im2col_buf;
        #ifdef PROFILE
        uint32_t sub_e = us_ticker_read();
        sub_d += (float)(sub_e-sub_s)/1000;
        #endif

        #ifdef DUBUG
        fprintf(stderr, "Reconstruction finished\n");
        #endif
    }

    #ifdef DUBUG
        fprintf(stderr, "Conv 1 finished\n");
    #endif

    uint32_t all_e = us_ticker_read();
    all_d = (float)(all_e-all_s)/1000;

    #ifdef DUBUG
        fprintf(stderr, "Conv 1 finished\n");
        fprintf(stderr, "%f\n", all_d);
    #endif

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

    printf("All %.2f ms; slice : (%.2f ms, %d) ; Two-row mat_mult: (%.2f ms, %d);\r\n \n [ H = %d ] latency (ms) | number of centroids : \n \n %.2f %d\r\n \n",
            all_d,
            in_slice_d/slice_cnt,
            slice_cnt,
            mat_mult_d/mat_mult_cnt,
            mat_mult_cnt
    );

#ifdef PRINT
        fprintf(stderr, "%f\n", all_d);
    printf("Cluster All %.2f ms\n", all_d);
#endif

    #ifdef DUBUG
        fprintf(stderr, "Conv 1 finished\n");
    #endif

    return (ARM_MATH_SUCCESS);
}

/**
 * @} end of NNConv group
 */
