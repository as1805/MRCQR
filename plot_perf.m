% plot_perf.m
% Speed comparison: MRCQR (FP64/FP32/FP16) vs CholQR2.
% m = 2^20, n = 2^4 to 2^11 (powers of two).
%
% Paste driver_perf MATLAB DATA here, then run.
% Produces: perf_time.eps, perf_speedup.eps, perf_flops.eps

% === MATLAB DATA (m=2^20, n=10:10:500, trials=5) ===

cols = 10:10:500;

fp64_times = [
  0.00132331  0.00259828  0.00362984  0.00522006  0.00681194  0.00784453  0.00978122  0.01080329  0.01222810  0.01404817
  0.01524210  0.01717665  0.02002637  0.02114617  0.02257485  0.02363829  0.02561978  0.02747962  0.02874396  0.03142601
  0.03307148  0.03441071  0.03663210  0.03772986  0.03996349  0.04465551  0.04582020  0.04711091  0.05047430  0.05162045
  0.05230095  0.05331317  0.05701614  0.05852064  0.05991309  0.06174700  0.06393372  0.06534177  0.07020349  0.07137955
  0.07325120  0.07498527  0.07640209  0.07842191  0.08276283  0.08436508  0.08623453  0.08736582  0.08969627  0.09181267
];

fp32_times = [
  0.00117746  0.00232662  0.00323360  0.00470829  0.00614803  0.00705528  0.00885898  0.00977471  0.01105633  0.01275407
  0.01380632  0.01561521  0.01833505  0.01932492  0.02061094  0.02156385  0.02339044  0.02518351  0.02629884  0.02883149
  0.03037306  0.03155029  0.03368898  0.03463395  0.03671564  0.04129437  0.04235462  0.04346090  0.04674462  0.04781660
  0.04830462  0.04917741  0.05278242  0.05418351  0.05538978  0.05711942  0.05921414  0.06049807  0.06511556  0.06624225
  0.06790983  0.06958466  0.07086718  0.07265690  0.07695063  0.07847631  0.08015068  0.08120399  0.08346356  0.08537760
];

fp16_times = [
  0.00110148  0.00219097  0.00304306  0.00445927  0.00582902  0.00667034  0.00840665  0.00926198  0.01047773  0.01211447
  0.01308466  0.01484010  0.01748881  0.01841027  0.01962890  0.02053125  0.02228503  0.02400189  0.02504537  0.02750374
  0.02898949  0.03015126  0.03214541  0.03303474  0.03505382  0.03939901  0.04045546  0.04169366  0.04483110  0.04575590
  0.04620506  0.04702985  0.05057358  0.05186615  0.05306499  0.05469316  0.05671870  0.05792487  0.06262861  0.06355837
  0.06515095  0.06678069  0.06796929  0.06973763  0.07413077  0.07530861  0.07695178  0.07789430  0.08008042  0.08200992
];

cholqr2_times = [
  0.00092666  0.00185790  0.00252036  0.00385847  0.00514392  0.00585722  0.00767535  0.00834609  0.00940545  0.01103329
  0.01184426  0.01340566  0.01637551  0.01716410  0.01821886  0.01894772  0.02082801  0.02233365  0.02322037  0.02620715
  0.02754895  0.02851122  0.03061907  0.03117516  0.03308948  0.03849034  0.03942996  0.04031923  0.04466299  0.04557593
  0.04455208  0.04520664  0.04986803  0.05095929  0.05190594  0.05329947  0.05513150  0.05609156  0.06248537  0.06319663
  0.06465333  0.06615401  0.06723201  0.06862868  0.07439643  0.07573162  0.07722226  0.07794257  0.08002138  0.08176398
];


% 49 values (n=10:10:490); n=500 not available
HSBY_times = [
  0.00188642  0.00371166  0.00470788  0.00638324  0.00814792  0.00950274  0.01251600  0.01306250  0.01474110  0.01699040
  0.01856150  0.02083720  0.02445290  0.02652550  0.02898540  0.03154230  0.03571230  0.03893680  0.04340390  0.04898410
  0.05301700  0.05780490  0.06170560  0.06656120  0.07120550  0.08211800  0.08710300  0.09060100  0.09858680  0.10052200
  0.10636400  0.11154800  0.12365400  0.12946900  0.13551800  0.14397900  0.15028600  0.15103000  0.22605500  0.17390200
  0.18754900  0.19203700  0.22790400  0.28273200  0.23129100  0.24211900  0.25230400  0.25018500  0.31657100    nan
];



% -----------------------------------------------------------------------
% Flatten timing arrays to 1×50 row vectors (row-major: transpose then flatten)
fp64_times    = reshape(fp64_times',    1, []);
fp32_times    = reshape(fp32_times',    1, []);
fp16_times    = reshape(fp16_times',    1, []);
cholqr2_times = reshape(cholqr2_times', 1, []);
HSBY_times    = reshape(HSBY_times',    1, []);

% Pad HSBY_times to 50 entries if it has fewer (n=500 may be missing)
if length(HSBY_times) < length(cols)
    HSBY_times(end+1:length(cols)) = NaN;
end

% -----------------------------------------------------------------------
lw = 4; ms = 8; fs = 23;
m_val = 2^20;

% Speedup relative to HSBY (positive = faster than HSBY)
% Use only indices where HSBY data exists (n=10:10:490, i.e. first 49 points)
NH = length(HSBY_times);   % 49
cols_H = cols(1:NH);
speedup_fp64 = (HSBY_times ./ fp64_times(1:NH) - 1) * 100;
speedup_fp32 = (HSBY_times ./ fp32_times(1:NH) - 1) * 100;
speedup_fp16 = (HSBY_times ./ fp16_times(1:NH) - 1) * 100;

% -----------------------------------------------------------------------
% Figure 1: % speedup relative to MRCQR Double
% -----------------------------------------------------------------------
fig1 = figure;
set(gca, 'FontSize', fs, 'LineWidth', 3);
hold on;

plot(cols_H, speedup_fp16, '-vm', 'DisplayName', 'MRCQR (Half)',   'LineWidth', lw, 'MarkerSize', ms, 'MarkerFaceColor', 'm');
plot(cols_H, speedup_fp32, '-^r', 'DisplayName', 'MRCQR (Single)', 'LineWidth', lw, 'MarkerSize', ms, 'MarkerFaceColor', 'r');
plot(cols_H, speedup_fp64, '-ob', 'DisplayName', 'MRCQR (Double)', 'LineWidth', lw, 'MarkerSize', ms, 'MarkerFaceColor', 'b');
legend('show', 'Location', 'best', 'FontSize', fs-3);

yline(0, '--k', 'LineWidth', lw, 'DisplayName', 'HSBY');

set(gca, 'FontSize', fs, 'LineWidth', 3);
yticks(-60:20:100);
yticklabels(arrayfun(@(x) sprintf('%d%%', x), -60:20:100, 'UniformOutput', false));
xlabel('Number of columns $n$',                'Interpreter', 'latex', 'FontSize', fs+2);
ylabel('Speedup relative to HSBY',   'Interpreter', 'latex', 'FontSize', fs);
xlim([0 200]);
ylim([-10 90]);

set(fig1, 'Units', 'inches', 'Position', [0 0 10 7]);
set(fig1, 'PaperUnits', 'inches', 'PaperSize', [10 7], 'PaperPosition', [0 0 10 7]);
set(gca, 'LooseInset', get(gca,'TightInset') + [0 0 0 0.1]);
print(fig1, 'perf_speedup.eps', '-depsc', '-r300');
fprintf('Saved: perf_speedup.eps\n');

%% -----------------------------------------------------------------------
% Figure 2: absolute time (log scale)
% -----------------------------------------------------------------------
fig2 = figure;
set(gca, 'FontSize', fs, 'LineWidth', 3);
hold on;

plot(cols, fp64_times, '-ob', 'DisplayName', 'MRCQR (Double)', 'LineWidth', 3, 'MarkerSize', ms, 'MarkerFaceColor', 'b');
plot(cols, fp32_times, '-^r', 'DisplayName', 'MRCQR (Single)', 'LineWidth', 3, 'MarkerSize', ms, 'MarkerFaceColor', 'r');
plot(cols, fp16_times, '-vm', 'DisplayName', 'MRCQR (Half)',   'LineWidth', 3, 'MarkerSize', ms, 'MarkerFaceColor', 'm');
plot(cols, HSBY_times, '--+k','DisplayName', 'HSBY',           'LineWidth', 3, 'MarkerSize', ms);

set(gca, 'YScale', 'log', 'YTick', 10.^(-4:1), 'FontSize', fs, 'LineWidth', 3);
xlabel('Number of columns $n$', 'Interpreter', 'latex', 'FontSize', fs+2);
ylabel('Time (s)',               'Interpreter', 'latex', 'FontSize', fs+2);
legend('show', 'Location', 'northwest', 'FontSize', fs-3);
xlim([0 500]);

set(fig2, 'Units', 'inches', 'Position', [0 0 10 7]);
set(fig2, 'PaperUnits', 'inches', 'PaperSize', [10 7], 'PaperPosition', [0 0 10 7]);
set(gca, 'LooseInset', get(gca,'TightInset') + [0 0 0 0.1]);
print(fig2, 'perf_time.eps', '-depsc', '-r300');
fprintf('Saved: perf_time.eps\n');

% -----------------------------------------------------------------------
% Figure 3: effective GFLOP/s (reference: 2mn^2)
% -----------------------------------------------------------------------
flops = 2 * m_val * cols.^2;

gflops_fp64 = flops ./ fp64_times / 1e9;
gflops_fp32 = flops ./ fp32_times / 1e9;
gflops_fp16 = flops ./ fp16_times / 1e9;
gflops_HSBY = flops ./ HSBY_times / 1e9;

fig3 = figure;
set(gca, 'FontSize', fs, 'LineWidth', 3);
hold on;

plot(cols, gflops_fp64, '-ob', 'DisplayName', 'MRCQR (Double)', 'LineWidth', 3, 'MarkerSize', ms, 'MarkerFaceColor', 'b');
plot(cols, gflops_fp32, '-^r', 'DisplayName', 'MRCQR (Single)', 'LineWidth', 3, 'MarkerSize', ms, 'MarkerFaceColor', 'r');
plot(cols, gflops_fp16, '-vm', 'DisplayName', 'MRCQR (Half)',   'LineWidth', 3, 'MarkerSize', ms, 'MarkerFaceColor', 'm');
plot(cols, gflops_HSBY, '--+k','DisplayName', 'HSBY',           'LineWidth', 3, 'MarkerSize', ms);

set(gca, 'FontSize', fs, 'LineWidth', 3);
xlabel('Number of columns $n$',               'Interpreter', 'latex', 'FontSize', fs+2);
ylabel('Effective GFLOP/s  ($2mn^2$ / time)', 'Interpreter', 'latex', 'FontSize', fs);
legend('show', 'Location', 'best', 'FontSize', fs-3);
xlim([0 500]);

set(fig3, 'Units', 'inches', 'Position', [0 0 10 7]);
set(fig3, 'PaperUnits', 'inches', 'PaperSize', [10 7], 'PaperPosition', [0 0 10 7]);
set(gca, 'LooseInset', get(gca,'TightInset') + [0 0 0 0.1]);
print(fig3, 'perf_flops.eps', '-depsc', '-r300');
fprintf('Saved: perf_flops.eps\n');
