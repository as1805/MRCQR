% plot_sketch_precision.m
% Grouped stacked bar: sketch sub-operation cost across FP64 / FP32 / FP16.
% Stacking order (bottom to top): DiagMult | FFT | SketchQR
% Shows which operations benefit from lower precision and which do not.
% Data from driver_profile (m=2^20, 10 trials).  Produces: sketch_precision.eps

% === Sub-operation times for the sketch phase (ms) ===
% [DiagMlt, FFT, SketchQR]   (Select folded into SketchQR — negligible)

% Columns: [SketchQR, DiagMlt, FFT]  (bottom to top; Select folded into SketchQR)
% n = 32
s64_n32 = [0.148+0.020,  0.258,  0.834];
s32_n32 = [0.145+0.021,  0.194,  0.475];
s16_n32 = [0.145+0.020,  0.179,  0.282];

% n = 64
s64_n64 = [0.192+0.022,  0.511,  1.642];
s32_n64 = [0.176+0.021,  0.379,  0.943];
s16_n64 = [0.175+0.021,  0.344,  0.568];

% n = 128
s64_n128 = [0.440+0.024,  1.016,  3.238];
s32_n128 = [0.405+0.024,  0.750,  1.884];
s16_n128 = [0.403+0.024,  0.684,  1.121];

n_plot = [32, 64, 128];
NP     = length(n_plot);

% -----------------------------------------------------------------------
% Bar matrix: one row per bar, order within each n group: FP64, FP32, FP16
% -----------------------------------------------------------------------
bar_data = [
    s64_n32;  s32_n32;  s16_n32;
    s64_n64;  s32_n64;  s16_n64;
    s64_n128; s32_n128; s16_n128;
];

% Colors (bottom to top)
c_diag = [0.85, 0.50, 0.10];   % warm orange  — DiagMult
c_fft  = [0.15, 0.55, 0.55];   % teal         — FFT
c_skqr = [0.50, 0.35, 0.65];   % purple       — SketchQR (barely changes)

fig = figure;
set(gca, 'FontSize', 26, 'LineWidth', 2.5);

b = bar(bar_data, 'stacked');
b(1).FaceColor = c_skqr;
b(2).FaceColor = c_diag;
b(3).FaceColor = c_fft;

hold on;

% Vertical dividers between n groups
for k = 1:NP-1
    xline(3*k + 0.5, '--', 'Color', [0.6 0.6 0.6], 'LineWidth', 1.5, ...
        'HandleVisibility', 'off');
end

% Tighten x-axis (3*NP bars)
xlim([0.4, 3*NP + 0.6]);

% Extend y-axis for annotation space
ylims = ylim;
ylim([ylims(1), ylims(2) * 1.18]);
ylims = ylim;

set(gca, 'FontSize', 26, 'LineWidth', 2.5);

% x-tick labels (bold)
xtick_labels = {};
for k = 1:NP
    xtick_labels{3*k-2} = '\textbf{Double}';
    xtick_labels{3*k-1} = '\textbf{Single}';
    xtick_labels{3*k}   = '\textbf{Half}';
end
set(gca, 'XTick', 1:3*NP, 'XTickLabel', xtick_labels, ...
    'TickLabelInterpreter', 'latex', 'FontSize', 22, 'LineWidth', 2.5);

ylabel('\textbf{Sketch time (ms)}', 'Interpreter', 'latex', 'FontSize', 28);

legend({'\textbf{SketchQR}', '\textbf{DiagMult}', '\textbf{FFT}'}, ...
    'Interpreter', 'latex', 'FontSize', 21, 'Location', 'northwest');

% n-group labels
y_label = ylims(2) * 0.97;
for k = 1:NP
    text(3*k - 1, y_label, sprintf('$\\mathbf{n = %d}$', n_plot(k)), ...
        'Interpreter', 'latex', 'FontSize', 24, ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'top');
end

set(fig, 'Units', 'inches', 'Position', [0 0 13 7]);
set(fig, 'PaperUnits', 'inches', 'PaperSize', [13 7], 'PaperPosition', [0 0 13 7]);
set(gca, 'LooseInset', get(gca,'TightInset') + [0 0 0.15 0.1]);
print(fig, 'sketch_precision.eps', '-depsc', '-r300');
fprintf('Saved: sketch_precision.eps\n');
