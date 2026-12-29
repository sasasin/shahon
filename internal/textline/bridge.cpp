#include "bridge.h"

#include <algorithm>
#include <cstdio>
#include <fcntl.h>
#include <iostream>
#include <mutex>
#include <streambuf>
#include <unistd.h>
#include <vector>

#include "line_detect.h"
#include "process.h"

// Global state required by textline_detect/*.cpp (originally defined in main.cpp).
double ruby_cutoff = 0.25;
double rubybase_cutoff = 0.75;
double space_cutoff = 0.5;
double emphasis_cutoff = 0.5;
float line_valueth = 0.25f;
float sep_valueth = 0.15f;
float sep_valueth2 = 0.2f;
const float sep_clusterth = 10.0f;
const int linearea_th = 20;
double allowwidth_next = 1.0;
int scale = 4;

int run_mode = 0;
int width = 0;
int height = 0;

namespace {
std::mutex g_textline_mutex;

class NullBuf : public std::streambuf {
protected:
    int overflow(int c) override { return c; }
};

struct StderrSilencer {
    bool active = false;
    int saved_fd = -1;
    std::streambuf* saved_cerr = nullptr;
    NullBuf null_buf;

    explicit StderrSilencer(bool suppress) {
        if (!suppress) return;
        std::cerr.flush();
        fflush(stderr);
        saved_cerr = std::cerr.rdbuf(&null_buf);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            saved_fd = dup(STDERR_FILENO);
            if (saved_fd >= 0) {
                dup2(devnull, STDERR_FILENO);
            }
            close(devnull);
        }
        active = true;
    }

    ~StderrSilencer() {
        if (!active) return;
        std::cerr.flush();
        fflush(stderr);
        if (saved_fd >= 0) {
            dup2(saved_fd, STDERR_FILENO);
            close(saved_fd);
        }
        if (saved_cerr != nullptr) {
            std::cerr.rdbuf(saved_cerr);
        }
    }
};
}

extern "C" int ftcn_textline_detect(
    const ftcn_textline_params* params,
    int32_t im_width,
    int32_t im_height,
    const float* lineimage,
    const float* sepimage,
    int32_t box_count,
    const ftcn_textline_input_box* in_boxes,
    int32_t out_cap,
    ftcn_textline_output_box* out_boxes) {
    if (params == nullptr || im_width <= 0 || im_height <= 0 || box_count < 0) {
        return -1;
    }
    if (box_count == 0) {
        return 0;
    }
    if (lineimage == nullptr || sepimage == nullptr || in_boxes == nullptr) {
        return -1;
    }
    if (out_cap > 0 && out_boxes == nullptr) {
        return -1;
    }

    std::lock_guard<std::mutex> lock(g_textline_mutex);

    ruby_cutoff = params->ruby_cutoff;
    rubybase_cutoff = params->rubybase_cutoff;
    space_cutoff = params->space_cutoff;
    emphasis_cutoff = params->emphasis_cutoff;
    line_valueth = params->line_valueth;
    sep_valueth = params->sep_valueth;
    sep_valueth2 = params->sep_valueth2;
    allowwidth_next = params->allowwidth_next;

    run_mode = 0;
    width = im_width;
    height = im_height;

    const size_t map_size = static_cast<size_t>(im_width) * static_cast<size_t>(im_height);
    std::vector<float> line_vec(lineimage, lineimage + map_size);
    std::vector<float> sep_vec(sepimage, sepimage + map_size);

    std::vector<charbox> boxes(box_count);
    for (int32_t i = 0; i < box_count; i++) {
        boxes[i].id = i;
        boxes[i].block = -1;
        boxes[i].idx = -1;
        boxes[i].subidx = -1;
        boxes[i].subtype = 0;
        boxes[i].direction = 0;
        boxes[i].double_line = 0;
        boxes[i].cx = in_boxes[i].cx;
        boxes[i].cy = in_boxes[i].cy;
        boxes[i].w = in_boxes[i].w;
        boxes[i].h = in_boxes[i].h;
        boxes[i].code1 = in_boxes[i].code1;
        boxes[i].code2 = in_boxes[i].code2;
        boxes[i].code4 = in_boxes[i].code4;
        boxes[i].code8 = in_boxes[i].code8;

        // Match main.cpp bit flags exactly.
        if (boxes[i].code2 > rubybase_cutoff) {
            boxes[i].subtype |= 2;
        }
        if (boxes[i].code1 > ruby_cutoff) {
            boxes[i].subtype |= 2 + 4;
        }
        if (boxes[i].code8 > space_cutoff) {
            boxes[i].subtype |= 8;
        }
        if (boxes[i].code4 > emphasis_cutoff) {
            boxes[i].subtype |= 16;
        }
    }

    {
        StderrSilencer silencer(params->verbose == 0);
        process(line_vec, sep_vec, boxes);
    }

    std::sort(boxes.begin(), boxes.end(), [](const charbox& a, const charbox& b) {
        if (a.block != b.block) return a.block < b.block;
        if (a.idx != b.idx) return a.idx < b.idx;
        if (a.subidx != b.subidx) return a.subidx < b.subidx;
        return a.id < b.id;
    });

    const int32_t total = static_cast<int32_t>(boxes.size());
    const int32_t n_copy = std::min(total, out_cap);
    for (int32_t i = 0; i < n_copy; i++) {
        out_boxes[i].id = boxes[i].id;
        out_boxes[i].block = boxes[i].block;
        out_boxes[i].idx = boxes[i].idx;
        out_boxes[i].subidx = boxes[i].subidx;
        out_boxes[i].subtype = boxes[i].subtype;
    }
    return total;
}
