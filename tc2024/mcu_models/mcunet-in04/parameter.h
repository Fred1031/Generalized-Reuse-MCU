#define DATA_OUT_CH 3
#define DATA_OUT_DIM 32

#define CONV1_IN_DIM 32
#define CONV1_IN_CH 3
#define CONV1_KER_DIM 3
#define CONV1_PAD 1
#define CONV1_STRIDE 1
#define CONV1_OUT_CH 25
#define CONV1_OUT_DIM 32

#define POOL1_IN_DIM 28
#define POOL1_IN_CH 6
#define POOL1_KER_DIM 2
#define POOL1_STRIDE 2
#define POOL1_PAD 0
#define POOL1_OUT_DIM 14

#define RELU1_OUT_CH 6
#define RELU1_OUT_DIM 14

#define CONV1_OUT_X 32
#define CONV1_OUT_Y 32

#define CONV2_OUT_CH 36
#define CONV2_IN_X CONV1_OUT_X
#define CONV2_IN_Y CONV1_OUT_Y
#define CONV2_DS_KX 3
#define CONV2_DS_KY 3
#define CONV2_DS_SX 1
#define CONV2_DS_SY 1
#define CONV2_DS_PX 1
#define CONV2_DS_PY 1
#define CONV2_OUT_X 32
#define CONV2_OUT_Y 32
#define CONV2_DS_BIAS_LSHIFT 2
#define CONV2_DS_OUT_RSHIFT 5
#define CONV2_PW_BIAS_LSHIFT 4
#define CONV2_PW_OUT_RSHIFT 8

#define CONV3_OUT_CH 50
#define CONV3_IN_X CONV2_OUT_X
#define CONV3_IN_Y CONV2_OUT_Y
#define CONV3_DS_KX 3
#define CONV3_DS_KY 3
#define CONV3_DS_SX 2
#define CONV3_DS_SY 2
#define CONV3_DS_PX 1
#define CONV3_DS_PY 1
#define CONV3_OUT_X 16
#define CONV3_OUT_Y 16
#define CONV3_DS_BIAS_LSHIFT 2
#define CONV3_DS_OUT_RSHIFT 4
#define CONV3_PW_BIAS_LSHIFT 5
#define CONV3_PW_OUT_RSHIFT 8

#define CONV4_OUT_CH 36
#define CONV4_IN_X 16
#define CONV4_IN_Y 16
#define CONV4_DS_KX 3
#define CONV4_DS_KY 3
#define CONV4_DS_SX 1
#define CONV4_DS_SY 1
#define CONV4_DS_PX 1
#define CONV4_DS_PY 1
#define CONV4_OUT_X CONV4_IN_X
#define CONV4_OUT_Y CONV4_IN_Y
#define CONV4_DS_BIAS_LSHIFT 3
#define CONV4_DS_OUT_RSHIFT 5
#define CONV4_PW_BIAS_LSHIFT 5
#define CONV4_PW_OUT_RSHIFT 7

#define CONV5_OUT_CH 68
#define CONV5_IN_X CONV4_OUT_X
#define CONV5_IN_Y CONV4_OUT_Y
#define CONV5_DS_KX 3
#define CONV5_DS_KY 3
#define CONV5_DS_SX 2
#define CONV5_DS_SY 2
#define CONV5_DS_PX 1
#define CONV5_DS_PY 1
#define CONV5_OUT_X 8
#define CONV5_OUT_Y 8
#define CONV5_DS_BIAS_LSHIFT 3
#define CONV5_DS_OUT_RSHIFT 5
#define CONV5_PW_BIAS_LSHIFT 5
#define CONV5_PW_OUT_RSHIFT 8

#define CONV6_OUT_CH 68
#define CONV6_IN_X CONV5_OUT_X
#define CONV6_IN_Y CONV5_OUT_Y
#define CONV6_DS_KX 3
#define CONV6_DS_KY 3
#define CONV6_DS_SX 1
#define CONV6_DS_SY 1
#define CONV6_DS_PX 1
#define CONV6_DS_PY 1
#define CONV6_OUT_X CONV6_IN_X
#define CONV6_OUT_Y CONV6_IN_Y
#define CONV6_DS_BIAS_LSHIFT 3
#define CONV6_DS_OUT_RSHIFT 5
#define CONV6_PW_BIAS_LSHIFT 5
#define CONV6_PW_OUT_RSHIFT 8

#define CONV7_OUT_CH 91
#define CONV7_IN_X CONV6_OUT_X
#define CONV7_IN_Y CONV6_OUT_Y
#define CONV7_DS_KX 3
#define CONV7_DS_KY 3
#define CONV7_DS_SX 2
#define CONV7_DS_SY 2
#define CONV7_DS_PX 1
#define CONV7_DS_PY 1
#define CONV7_OUT_X 4
#define CONV7_OUT_Y 4
#define CONV7_DS_BIAS_LSHIFT 3
#define CONV7_DS_OUT_RSHIFT 5
#define CONV7_PW_BIAS_LSHIFT 5
#define CONV7_PW_OUT_RSHIFT 8

#define CONV8_OUT_CH 61
#define CONV8_IN_X CONV7_OUT_X
#define CONV8_IN_Y CONV7_OUT_Y
#define CONV8_DS_KX 3
#define CONV8_DS_KY 3
#define CONV8_DS_SX 1
#define CONV8_DS_SY 1
#define CONV8_DS_PX 1
#define CONV8_DS_PY 1
#define CONV8_OUT_X CONV8_IN_X
#define CONV8_OUT_Y CONV8_IN_Y
#define CONV8_DS_BIAS_LSHIFT 3
#define CONV8_DS_OUT_RSHIFT 5
#define CONV8_PW_BIAS_LSHIFT 5
#define CONV8_PW_OUT_RSHIFT 8

#define CONV9_OUT_CH 39
#define CONV9_IN_X CONV8_OUT_X
#define CONV9_IN_Y CONV8_OUT_Y
#define CONV9_DS_KX 3
#define CONV9_DS_KY 3
#define CONV9_DS_SX 1
#define CONV9_DS_SY 1
#define CONV9_DS_PX 1
#define CONV9_DS_PY 1
#define CONV9_OUT_X CONV9_IN_X
#define CONV9_OUT_Y CONV9_IN_Y
#define CONV9_DS_BIAS_LSHIFT 3
#define CONV9_DS_OUT_RSHIFT 5
#define CONV9_PW_BIAS_LSHIFT 5
#define CONV9_PW_OUT_RSHIFT 8

#define CONV10_OUT_CH 25
#define CONV10_IN_X CONV9_OUT_X
#define CONV10_IN_Y CONV9_OUT_Y
#define CONV10_DS_KX 3
#define CONV10_DS_KY 3
#define CONV10_DS_SX 1
#define CONV10_DS_SY 1
#define CONV10_DS_PX 1
#define CONV10_DS_PY 1
#define CONV10_OUT_X CONV10_IN_X
#define CONV10_OUT_Y CONV10_IN_Y
#define CONV10_DS_BIAS_LSHIFT 3
#define CONV10_DS_OUT_RSHIFT 5
#define CONV10_PW_BIAS_LSHIFT 5
#define CONV10_PW_OUT_RSHIFT 8

#define CONV11_OUT_CH 23
#define CONV11_IN_X CONV10_OUT_X
#define CONV11_IN_Y CONV10_OUT_Y
#define CONV11_DS_KX 3
#define CONV11_DS_KY 3
#define CONV11_DS_SX 1
#define CONV11_DS_SY 1
#define CONV11_DS_PX 1
#define CONV11_DS_PY 1
#define CONV11_OUT_X CONV11_IN_X
#define CONV11_OUT_Y CONV11_IN_Y
#define CONV11_DS_BIAS_LSHIFT 3
#define CONV11_DS_OUT_RSHIFT 5
#define CONV11_PW_BIAS_LSHIFT 5
#define CONV11_PW_OUT_RSHIFT 8

#define CONV12_OUT_CH 21
#define CONV12_IN_X CONV11_OUT_X
#define CONV12_IN_Y CONV11_OUT_Y
#define CONV12_DS_KX 3
#define CONV12_DS_KY 3
#define CONV12_DS_SX 1
#define CONV12_DS_SY 1
#define CONV12_DS_PX 1
#define CONV12_DS_PY 1
#define CONV12_OUT_X CONV12_IN_X
#define CONV12_OUT_Y CONV12_IN_Y
#define CONV12_DS_BIAS_LSHIFT 3
#define CONV12_DS_OUT_RSHIFT 5
#define CONV12_PW_BIAS_LSHIFT 5
#define CONV12_PW_OUT_RSHIFT 8

#define CONV13_OUT_CH 30
#define CONV13_IN_X CONV12_OUT_X
#define CONV13_IN_Y CONV12_OUT_Y
#define CONV13_DS_KX 3
#define CONV13_DS_KY 3
#define CONV13_DS_SX 2
#define CONV13_DS_SY 2
#define CONV13_DS_PX 1
#define CONV13_DS_PY 1
#define CONV13_OUT_X 2
#define CONV13_OUT_Y 2
#define CONV13_DS_BIAS_LSHIFT 3
#define CONV13_DS_OUT_RSHIFT 5
#define CONV13_PW_BIAS_LSHIFT 5
#define CONV13_PW_OUT_RSHIFT 8

#define CONV14_OUT_CH 148
#define CONV14_IN_X CONV13_OUT_X
#define CONV14_IN_Y CONV13_OUT_Y
#define CONV14_DS_KX 3
#define CONV14_DS_KY 3
#define CONV14_DS_SX 2
#define CONV14_DS_SY 2
#define CONV14_DS_PX 1
#define CONV14_DS_PY 1
#define CONV14_OUT_X 8
#define CONV14_OUT_Y 8
#define CONV14_DS_BIAS_LSHIFT 3
#define CONV14_DS_OUT_RSHIFT 5
#define CONV14_PW_BIAS_LSHIFT 5
#define CONV14_PW_OUT_RSHIFT 8

#define OUT_DIM 10

#define FINAL_FC_BIAS_LSHIFT 2
#define FINAL_FC_OUT_RSHIFT 7

#define IP1_IN_DIM 400
#define IP1_OUT_DIM 10

#define DATA_RSHIFT 0
#define CONV1_BIAS_LSHIFT 0
#define CONV1_OUT_RSHIFT 9
#define CONV2_BIAS_LSHIFT 0
#define CONV2_OUT_RSHIFT 9
#define CONV3_BIAS_LSHIFT 0
#define CONV3_OUT_RSHIFT 9
#define IP1_BIAS_LSHIFT 3
#define IP1_OUT_RSHIFT 5

#define LSH_L 144 // sub-vector length L; for LAYOUT_TYPE 3 and 4 a sub-vector is a 2 x (L/2) block
#define LSH_H 1
#define LSH_2_to_H 4096
#define MAX_NUM_OF_CENTROIDS 200

#define LSH_L2 16
#define LSH_H2 11
#define N_SUB_VEC 15 // 5*5* 16/16 = 25

// For Data Layout
#define LAYOUT_TYPE 0
#define TILE_FACTOR 2 // denotes the t in the layout; 2 if LAYOUT_TYPE == 3 or 4; 1 otherwise