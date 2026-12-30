package config

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// ParamConfig holds numeric detection and processing parameters compatible with param.config.
type ParamConfig struct {
	DetectCutOff   float32
	BlankCutoff    float64
	RubyCutoff     float64
	RubyBaseCutoff float64
	SpaceCutoff    float64
	EmphasisCutoff float64
	LineValueTh    float32
	SepValueTh     float32
	SepValueTh2    float32
	AllowWidthNext float64
	Resize         float64
	SleepWait      float64
	Deskew         bool
	DeskewMaxAngle float64

	// IgnoredKeys records Windows/GUI-only keys encountered in param.config.
	IgnoredKeys []string
}

// RubyConfig holds ruby annotation formatting settings compatible with ruby.config.
type RubyConfig struct {
	RawOutput     bool
	OutputText    bool
	OutputRuby    bool
	BeforeRuby    string
	SeparatorRuby string
	AfterRuby     string
}

// PathConfig holds output path settings compatible with path.config.
type PathConfig struct {
	OutputDir string
	Override  bool
}

var windowsOnlyKeys = map[string]bool{
	"use_TensorRT": true,
	"use_CUDA":     true,
	"use_DirectML": true,
	"DML_GPU_id":   true,
	"use_OpenVINO": true,
	"autostart":    true,
}

var rubyPattern = regexp.MustCompile("\uFFF9(.*?)\uFFFA(.*?)\uFFFB")

func DefaultParamConfig() ParamConfig {
	return ParamConfig{
		DetectCutOff:   0.35,
		BlankCutoff:    20.0,
		RubyCutoff:     0.25,
		RubyBaseCutoff: 0.75,
		SpaceCutoff:    0.5,
		EmphasisCutoff: 0.5,
		LineValueTh:    0.25,
		SepValueTh:     0.15,
		SepValueTh2:    0.2,
		AllowWidthNext: 1.0,
		Resize:         1.0,
		SleepWait:      0.0,
		Deskew:         false,
		DeskewMaxAngle: 10.0,
	}
}

func DefaultRubyConfig() RubyConfig {
	return RubyConfig{
		RawOutput:     false,
		OutputText:    true,
		OutputRuby:    true,
		BeforeRuby:    "\uff5c", // ｜
		SeparatorRuby: "\u300a", // 《
		AfterRuby:     "\u300b", // 》
	}
}

func DefaultPathConfig() PathConfig {
	return PathConfig{
		OutputDir: "",
		Override:  false,
	}
}

func parseKVFile(path string) map[string]string {
	out := make(map[string]string)
	data, err := os.ReadFile(path)
	if err != nil {
		return out
	}
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSuffix(line, "\r")
		idx := strings.IndexByte(line, ':')
		if idx < 0 {
			continue
		}
		out[line[:idx]] = line[idx+1:]
	}
	return out
}

func LoadParamConfig(configDir string) ParamConfig {
	cfg := DefaultParamConfig()
	raw := parseKVFile(filepath.Join(configDir, "param.config"))
	for k, v := range raw {
		if windowsOnlyKeys[k] {
			cfg.IgnoredKeys = append(cfg.IgnoredKeys, k)
			continue
		}
		f, err := strconv.ParseFloat(strings.TrimSpace(v), 64)
		if err != nil {
			continue
		}
		switch k {
		case "detect_cut_off":
			cfg.DetectCutOff = float32(f)
		case "blank_cutoff":
			cfg.BlankCutoff = f
		case "ruby_cutoff":
			cfg.RubyCutoff = f
		case "rubybase_cutoff":
			cfg.RubyBaseCutoff = f
		case "space_cutoff":
			cfg.SpaceCutoff = f
		case "emphasis_cutoff":
			cfg.EmphasisCutoff = f
		case "line_valueth":
			cfg.LineValueTh = float32(f)
		case "sep_valueth":
			cfg.SepValueTh = float32(f)
		case "sep_valueth2":
			cfg.SepValueTh2 = float32(f)
		case "allowwidth_next":
			cfg.AllowWidthNext = f
		case "resize":
			if f > 0 {
				cfg.Resize = f
			}
		case "sleep_wait":
			if f >= 0 {
				cfg.SleepWait = f
			}
		case "deskew":
			cfg.Deskew = f != 0
		case "deskew_max_angle":
			if f > 0 && f <= 25 {
				cfg.DeskewMaxAngle = f
			}
		}
	}
	return cfg
}

func LoadRubyConfig(configDir string) RubyConfig {
	cfg := DefaultRubyConfig()
	raw := parseKVFile(filepath.Join(configDir, "ruby.config"))
	if v, ok := raw["raw_output"]; ok {
		cfg.RawOutput = v == "1"
	}
	if v, ok := raw["output_text"]; ok {
		cfg.OutputText = v == "1"
	}
	if v, ok := raw["output_ruby"]; ok {
		cfg.OutputRuby = v == "1"
	}
	if v, ok := raw["before_ruby"]; ok {
		cfg.BeforeRuby = v
	}
	if v, ok := raw["separator_ruby"]; ok {
		cfg.SeparatorRuby = v
	}
	if v, ok := raw["after_ruby"]; ok {
		cfg.AfterRuby = v
	}
	return cfg
}

func LoadPathConfig(configDir string) PathConfig {
	cfg := DefaultPathConfig()
	raw := parseKVFile(filepath.Join(configDir, "path.config"))
	if v, ok := raw["output_dir"]; ok {
		cfg.OutputDir = v
	}
	if v, ok := raw["override"]; ok {
		cfg.Override = v == "1"
	}
	return cfg
}

// ResolveOutputPath determines the output .json file path with bunkoOCR-py collision numbering.
func ResolveOutputPath(inputPath, outputDir string, override bool) (string, error) {
	return ResolveOutputPathWithSuffix(inputPath, outputDir, "", override)
}

// ResolveOutputPathWithSuffix determines the output .json file path with an optional suffix
// before ".json" and bunkoOCR-py collision numbering. If inputPath ends in ".json", that trailing
// extension is stripped first to avoid generating ".json.json".
func ResolveOutputPathWithSuffix(inputPath, outputDir, suffix string, override bool) (string, error) {
	baseName := filepath.Base(inputPath)
	if strings.HasSuffix(strings.ToLower(baseName), ".json") {
		baseName = baseName[:len(baseName)-5]
	}

	var base string
	if outputDir != "" {
		if err := os.MkdirAll(outputDir, 0o755); err != nil {
			return "", err
		}
		base = filepath.Join(outputDir, baseName)
	} else {
		base = filepath.Join(filepath.Dir(inputPath), baseName)
	}

	cand := base + suffix + ".json"
	if override {
		return cand, nil
	}
	for n := 1; ; n++ {
		if _, err := os.Stat(cand); os.IsNotExist(err) {
			return cand, nil
		}
		cand = base + suffix + "." + strconv.Itoa(n) + ".json"
	}
}

// ApplyRuby replaces U+FFF9..U+FFFB control sequences according to RubyConfig.
func ApplyRuby(text string, cfg RubyConfig) string {
	if cfg.RawOutput {
		return text
	}
	return rubyPattern.ReplaceAllStringFunc(text, func(m string) string {
		sub := rubyPattern.FindStringSubmatch(m)
		if cfg.OutputRuby {
			return cfg.BeforeRuby + sub[1] + cfg.SeparatorRuby + sub[2] + cfg.AfterRuby
		}
		return cfg.BeforeRuby + sub[1] + cfg.AfterRuby
	})
}
