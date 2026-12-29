#ifndef FTCN_TEXTLINE_BRIDGE_H
#define FTCN_TEXTLINE_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double ruby_cutoff;
    double rubybase_cutoff;
    double space_cutoff;
    double emphasis_cutoff;
    float line_valueth;
    float sep_valueth;
    float sep_valueth2;
    double allowwidth_next;
    int32_t verbose;
} ftcn_textline_params;

typedef struct {
    float cx;
    float cy;
    float w;
    float h;
    float code1;
    float code2;
    float code4;
    float code8;
} ftcn_textline_input_box;

typedef struct {
    int32_t id;
    int32_t block;
    int32_t idx;
    int32_t subidx;
    int32_t subtype;
} ftcn_textline_output_box;

/*
 * Groups detected character boxes into blocks/lines and associates ruby annotations.
 * Thread-safe via an internal mutex because textline_detect stores parameters in globals.
 * Writes up to out_cap entries into out_boxes and returns the total number of output boxes
 * (which matches box_count when out_cap >= box_count). Returns -1 on invalid arguments.
 */
int ftcn_textline_detect(
    const ftcn_textline_params* params,
    int32_t im_width,
    int32_t im_height,
    const float* lineimage,
    const float* sepimage,
    int32_t box_count,
    const ftcn_textline_input_box* in_boxes,
    int32_t out_cap,
    ftcn_textline_output_box* out_boxes);

#ifdef __cplusplus
}
#endif

#endif /* FTCN_TEXTLINE_BRIDGE_H */
