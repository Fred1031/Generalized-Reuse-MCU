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
 * (generalized reuse patterns); based on CMSIS-NN arm_convolve_HWC_q7_fast.c.
 */

/* ----------------------------------------------------------------------
 * Project:      CMSIS NN Library
 * Title:        arm_convolve_HWC_q7_fast.c
 * Description:  Fast Q7 version of convolution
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
 * @brief Fast Q7 convolution function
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
 * ch_im_in is multiple of 4    ( because of the SIMD32 read and swap )
 *
 * ch_im_out is multiple of 2    ( bacause 2x2 mat_mult kernel )
 *
 * The im2col converts the Q7 tensor input into Q15 column, which is stored in
 * bufferA. There is reordering happenning during this im2col process with
 * arm_q7_to_q15_reordered_no_shift. For every four elements, the second and
 * third elements are swapped.
 *
 * The computation kernel arm_nn_mat_mult_kernel_q7_q15_reordered does the
 * GEMM computation with the reordered columns.
 *
 * To speed-up the determination of the padding condition, we split the
 * computation into 3x3 parts, i.e., {top, mid, bottom} X {left, mid, right}.
 * This reduces the total number of boundary condition checks and improves
 * the data copying performance.
 */
q7_t sub_im2col_buf_fast[(32*32)*LSH_L];
q7_t proj_buf_fast[(32*32)*LSH_H];
uint16_t clusterID_buf_fast[(32*32)*1];
q15_t cnt_buf_fast[LSH_2_to_H*1];
q15_t reverseID_buf_fast[LSH_2_to_H*1];
q7_t cen_buf_fast[LSH_2_to_H*LSH_L];
q7_t tempRes_buf_fast[LSH_2_to_H*32];
arm_status arm_convolve_HWC_q7_fast_cluster(const q7_t *Im_in,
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
                                    const uint16_t H)
{
    /* Run the following code for Cortex-M4 and Cortex-M7 */

    int16_t i_out_y, i_out_x, i_ker_y, i_ker_x;

    /*
     *  Here we use bufferA as q15_t internally as computation are done with q15_t level
     *  im2col are done to output in q15_t format from q7_t input
     */

    q7_t *pBuffer = sub_im2col_buf_fast;
    const q7_t *pwt = wt;

    if (ch_im_in % 4 != 0 || ch_im_out % 2 != 0)
    {
        /* check if the input dimension meets the constraints */
        return ARM_MATH_SIZE_MISMATCH;
    }

    /*
     *  Here we split the entire matrix into three regions depending on the padding situation
     *    Top: i_out_y from 0 to padding - 1
     * Middle: i_out_y from padding to dim_im_out-padding-1
     * Bottom: i_out_y from dim_im_out-padding to dim_im_out-1
     */
    uint16_t n_sub = N_SUB_VEC;
    uint32_t all_s = us_ticker_read();
    float all_d = 0;
    float sub_d = 0;
    float slice_d = 0;
    float proj_d = 0;
    float transID_d = 0;
    float centroid_d = 0;
    float tempRs_d = 0;
    float recover_d = 0;
    for (int n = 0; n < n_sub; n++){
        uint32_t sub_s = us_ticker_read();
        arm_memset_q7(cnt_buf_fast, (q15_t)0, LSH_2_to_H * sizeof(q15_t));
        arm_memset_q7(reverseID_buf_fast, (q15_t)0, LSH_2_to_H * sizeof(q15_t));
        uint32_t slice_s = us_ticker_read();
        /* top part */
        for (i_out_y = 0; i_out_y < padding; i_out_y++)
        {
            for (i_out_x = 0; i_out_x < dim_im_out; i_out_x++)
            {
                for (int k = 0; k < dim_kernel; k++){
                    i_ker_y = i_out_y * stride - padding + (n*dim_kernel) + k;
                    i_ker_x = i_out_x * stride - padding + (n*dim_kernel) + k;
                    // Zero Padding
                    if (i_ker_y < 0 || i_ker_y >= dim_im_in || i_ker_x < 0 || i_ker_x >= dim_im_in)
                    {
                        memset(pBuffer, 0, sizeof(q15_t) * ch_im_in);
                    }
                    else
                    {
                        arm_q7_to_q15_reordered_no_shift(
                            (q7_t *)Im_in + (i_ker_y * dim_im_in + i_ker_x) * ch_im_in, pBuffer, ch_im_in);
                    }
                    pBuffer += ch_im_in;
                }
            }
        }
        /* middle part, here we also divide the x into left, mid and right */
        for (; i_out_y < dim_im_out - padding; i_out_y++)
        {
            /* left part */
            for (i_out_x = 0; i_out_x < padding; i_out_x++)
            {
                for (int k = 0; k < dim_kernel; k++){
                    i_ker_y = i_out_y * stride - padding + (n*dim_kernel) + k;
                    i_ker_x = i_out_x * stride - padding + (n*dim_kernel) + k;
                    // Zero Padding
                    if (i_ker_y < 0 || i_ker_y >= dim_im_in || i_ker_x < 0 || i_ker_x >= dim_im_in)
                    {
                        memset(pBuffer, 0, sizeof(q15_t) * ch_im_in);
                    }
                    else
                    {
                        arm_q7_to_q15_reordered_no_shift(
                            (q7_t *)Im_in + (i_ker_y * dim_im_in + i_ker_x) * ch_im_in, pBuffer, ch_im_in);
                    }
                    pBuffer += ch_im_in;
                }
            }
            /* mid part */
            for (; i_out_x < dim_im_out - padding; i_out_x++)
            {
                /* This part implements the im2col function */
                for (int k = 0; k < dim_kernel; k++){
                    i_ker_y = i_out_y * stride - padding + (n*dim_kernel) + k;
                    i_ker_x = i_out_x * stride - padding + (n*dim_kernel) + k;

                    arm_q7_to_q15_reordered_no_shift((q7_t *)Im_in +
                                                     (i_ker_y * dim_im_in + i_out_x * stride - padding) * ch_im_in,
                                                 pBuffer,
                                                 ch_im_in * dim_kernel);
                    pBuffer += ch_im_in * dim_kernel;
                }
            }
            /* right part */
            for (; i_out_x < dim_im_out; i_out_x++)
            {
                /* This part implements the im2col function */
                for (int k = 0; k < dim_kernel; k++){
                    i_ker_y = i_out_y * stride - padding + (n*dim_kernel) + k;
                    i_ker_x = i_out_x * stride - padding + (n*dim_kernel) + k;
                    // Zero Padding
                    if (i_ker_y < 0 || i_ker_y >= dim_im_in || i_ker_x < 0 || i_ker_x >= dim_im_in)
                    {
                        memset(pBuffer, 0, sizeof(q15_t) * ch_im_in);
                    }
                    else
                    {
                        arm_q7_to_q15_reordered_no_shift(
                            (q7_t *)Im_in + (i_ker_y * dim_im_in + i_ker_x) * ch_im_in, pBuffer, ch_im_in);
                    }
                    pBuffer += ch_im_in;
                }
            }
        }

        for (; i_out_y < dim_im_out; i_out_y++)
        {
            for (i_out_x = 0; i_out_x < dim_im_out; i_out_x++)
            {
                /* This part implements the im2col function */
                for (int k = 0; k < dim_kernel; k++){
                    i_ker_y = i_out_y * stride - padding + (n*dim_kernel) + k;
                    i_ker_x = i_out_x * stride - padding + (n*dim_kernel) + k;
                    // Zero Padding
                    if (i_ker_y < 0 || i_ker_y >= dim_im_in || i_ker_x < 0 || i_ker_x >= dim_im_in)
                    {
                        memset(pBuffer, 0, sizeof(q15_t) * ch_im_in);
                    }
                    else
                    {
                        arm_q7_to_q15_reordered_no_shift(
                            (q7_t *)Im_in + (i_ker_y * dim_im_in + i_ker_x) * ch_im_in, pBuffer, ch_im_in);
                    }
                    pBuffer += ch_im_in;
                }
            }
        }

        uint32_t slice_e = us_ticker_read();
        slice_d += (float)(slice_e-slice_s)/1000;

        // deep-reuse pre-processing
        uint32_t proj_s = us_ticker_read();
        arm_matrix_instance_q7 w;
        arm_matrix_instance_q7 im2col;
        arm_matrix_instance_q7 fp;
        q7_t status;
        arm_mat_init_q7(&w, LSH_L, LSH_H, (q7_t *)LST_wt);
        arm_mat_init_q7(&im2col, 32*32, LSH_L, (q7_t *)sub_im2col_buf_fast);
        arm_mat_init_q7(&fp, 32*32, LSH_H, (q7_t *)proj_buf_fast);
        arm_mat_mult_q7(&im2col, &w, &fp, &status);
        uint32_t proj_e = us_ticker_read();
        proj_d += (float)(proj_e-proj_s)/1000;
        uint32_t transID_s = us_ticker_read();
        for (int i = 0; i < 32*32; i++){
            uint16_t id = 0;
            for (int j = 0; j < LSH_H; j++){
                if (proj_buf_fast[i*LSH_H+j] > 0) id |= (1 << j);
            }
            clusterID_buf_fast[i] = id;
        }
        uint32_t transID_e = us_ticker_read();
        transID_d += (float)(transID_e-transID_s)/1000;

        uint32_t centroid_s = us_ticker_read();
        /* count first met vector as centroid */
        uint16_t* cid = clusterID_buf_fast;
        q15_t* cnt = cnt_buf_fast;
        q7_t* in2 = cen_buf_fast;
        q15_t num = 0;
        for (int i = 0; i < 32*32; i++){
            q7_t* in1 = sub_im2col_buf_fast;
            q15_t* rev = reverseID_buf_fast;
            in1 += (*cid)*LSH_L;
            rev += (*cid);
            if (*rev == 0){
                arm_add_q7(in1, in2, in2, LSH_L);
                *cnt = *cid;
                *rev = (*cnt)+1;
                cnt+=1;
                num+=1;
                in2+=1;
            }
            cid++;
        }
        uint32_t centroid_e = us_ticker_read();
        centroid_d += (float)(centroid_e-centroid_s)/1000;

        uint32_t tempRs_s = us_ticker_read();
        // centroid matrix times the weight sub-matrix
        arm_matrix_instance_q7 wt_p;
        arm_mat_init_q7(&wt_p, LSH_L, ch_im_out, pwt+(32*n*LSH_L));
        arm_matrix_instance_q7 cen_mat;
        arm_mat_init_q7(&cen_mat, num, LSH_L, (q7_t *)cen_buf_fast);
        arm_matrix_instance_q7 tempRes_mat;
        arm_mat_init_q7(&tempRes_mat, num, ch_im_out, (q7_t *)tempRes_buf_fast);
        arm_mat_mult_q7(&cen_mat, &wt_p, &tempRes_mat, &status);
        uint32_t tempRs_e = us_ticker_read();
        tempRs_d += (float)(tempRs_e-tempRs_s)/1000;

        uint32_t recover_s = us_ticker_read();
        cid = clusterID_buf_fast;
        q7_t* pOut = Im_out;
        for (int i = 0; i < 32*32; i++){
            q7_t* tempRes_p = tempRes_buf_fast;
            q15_t* rev = reverseID_buf_fast;
            rev += *cid;
            uint16_t idx = (*rev)-1;
            tempRes_p += idx*32;
            arm_add_q7(tempRes_p, pOut, pOut, 32);
            cid++;pOut+=32;
        }
        uint32_t recover_e = us_ticker_read();
        recover_d += (float)(recover_e-recover_s)/1000;

        pBuffer = sub_im2col_buf_fast;
        uint32_t sub_e = us_ticker_read();
        sub_d += (float)(sub_e-sub_s)/1000;
    }
    uint32_t all_e = us_ticker_read();
    all_d = (float)(all_e-all_s)/1000;
    /* top part */

    /* Return to application */
    return ARM_MATH_SUCCESS;
}

/**
 * @} end of NNConv group
 */
