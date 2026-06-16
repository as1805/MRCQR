% plot_breakdown.m
% Stacked bar: MRCQR (FP16) vs CholQR2 — algorithm-flow breakdown.
%
% Stacking order (bottom to top):
%   MRCQR FP16  : TrsmPre | GEMM | TrsmFin | Sketch      | 0
%   CholQR2     : TRSM1   | GEMM1 | TRSM2  | 0           | GEMM2
%
% The first three segments (TRSM|GEMM|TRSM) are equal in both bars.
% The 4th segment reveals each method's unique overhead:
%   orange = Sketch  (MRCQR),  maroon = extra GEMM  (CholQR2).
% When orange < maroon: MRCQR wins.  When orange > maroon: CholQR2 wins.
%
% Produces: breakdown.eps

% === Sub-operation times (ms) from driver_profile (m=2^20, 10 trials) ===

% MRCQR FP16: [TrsmPre, GEMM, TrsmFin, Sketch]
fp16 = [
    13.299,  2.291, 13.299,  4.506;   % n=256
    30.236,  8.923, 30.234,  9.668;   % n=512
    70.373, 42.364, 73.248, 20.155;   % n=1024
];

% CholQR2: [TRSM1, GEMM1, TRSM2, GEMM2]
cqr2 = [
    13.299,  2.287, 13.298,  2.294;   % n=256
    30.235,  8.897, 30.233,  8.935;   % n=512
    73.399, 42.294, 73.457, 42.465;   % n=1024
];

n_plot = [256, 512, 1024];
NP     = length(n_plot);

% -----------------------------------------------------------------------
% Build bar matrix: 5 columns per bar
%   Col 1: TRSM (pre / pass-1)   — blue
%   Col 2: GEMM (shared pass)    — red
%   Col 3: TRSM (fin / pass-2)   — blue  (hidden from legend)
%   Col 4: Sketch                — orange (MRCQR only)
%   Col 5: Extra GEMM            — maroon (CholQR2 only)
% -----------------------------------------------------------------------
bar_data = zeros(2*NP, 5);
for k = 1:NP
    % MRCQR FP16 row
    bar_data(2*k-1, :) = [fp16(k,1), fp16(k,2), fp16(k,3), fp16(k,4), 0        ];
    % CholQR2 row
    bar_data(2*k,   :) = [cqr2(k,1), cqr2(k,2), cqr2(k,3), 0,         cqr2(k,4)];
end

% Colors
c_trsm   = [0.25, 0.47, 0.70];   % steel blue
c_gemm   = [0.70, 0.10, 0.10];   % dark red
c_sketch = [0.93, 0.55, 0.10];   % orange
c_gemm2  = [0.45, 0.05, 0.20];   % maroon

fig = figure;
set(gca, 'FontSize', 26, 'LineWidth', 2.5);

b = bar(bar_data, 'stacked');
b(1).FaceColor = c_trsm;
b(2).FaceColor = c_gemm;
b(3).FaceColor = c_trsm;   b(3).HandleVisibility = 'off';
b(4).FaceColor = c_sketch;
b(5).FaceColor = c_gemm2;

hold on;

% Vertical dividers between n groups
for k = 1:NP-1
    xline(2*k + 0.5, '--', 'Color', [0.6 0.6 0.6], 'LineWidth', 1.5, ...
        'HandleVisibility', 'off');
end

% Tighten x-axis
xlim([0.4, 2*NP + 0.6]);

% Extend y-axis for annotation space
ylims = ylim;
ylim([ylims(1), ylims(2) * 1.18]);
ylims = ylim;

set(gca, 'FontSize', 26, 'LineWidth', 2.5);

% x-tick labels (bold)
xtick_labels = {};
for k = 1:NP
    xtick_labels{2*k-1} = '\textbf{MRCQR (Half)}';
    xtick_labels{2*k}   = '\textbf{CholQR2}';
end
set(gca, 'XTick', 1:2*NP, 'XTickLabel', xtick_labels, ...
    'TickLabelInterpreter', 'latex', 'FontSize', 22, 'LineWidth', 2.5);

ylabel('\textbf{Time (ms)}', 'Interpreter', 'latex', 'FontSize', 28);

legend({'\textbf{TRSM}', '\textbf{GEMM}', '\textbf{Sketch (MRCQR)}', '\textbf{Extra GEMM (CholQR2)}'}, ...
    'Interpreter', 'latex', 'FontSize', 21, 'Location', 'northwest');

% Annotations
y_label  = ylims(2) * 0.97;
y_winner = ylims(2) * 0.85;

for k = 1:NP
    text(2*k - 0.5, y_label, sprintf('$\\mathbf{n = %d}$', n_plot(k)), ...
        'Interpreter', 'latex', 'FontSize', 24, ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'top');
end

winners = {'\textbf{CholQR2 wins}', '\textbf{$\approx$ tied}', '\textbf{MRCQR (Half) wins}'};
for k = 1:NP
    text(2*k - 0.5, y_winner, winners{k}, ...
        'Interpreter', 'latex', 'FontSize', 21, 'Color', [0.10 0.10 0.10], ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'top');
end

set(fig, 'Units', 'inches', 'Position', [0 0 13 7]);
set(fig, 'PaperUnits', 'inches', 'PaperSize', [13 7], 'PaperPosition', [0 0 13 7]);
set(gca, 'LooseInset', get(gca,'TightInset') + [0 0 0 0.1]);
print(fig, 'breakdown.eps', '-depsc', '-r300');
fprintf('Saved: breakdown.eps\n');

