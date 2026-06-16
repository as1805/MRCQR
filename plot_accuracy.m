% plot_accuracy.m
% Accuracy vs. condition number for MRCQR (Double/Single/Half),
% CholQR2, and cuSOLVER geqrf.  Produces an EPS figure for the paper.
%
% Data from driver_accuracy (m=131072, n=50, c=3n).
% Paste updated MATLAB DATA block here to regenerate.

% === MATLAB DATA (m=1048576, n=50) ===
cond_A = [1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16];

% Deviation from orthonormality ||Q^T Q - I||_2
dev_double = [2.438064e-15, 2.244510e-15, 3.597975e-15, 2.660719e-15, 2.546647e-15, 2.281664e-15, 2.319329e-15, 2.242349e-15, 2.083496e-15, 2.808302e-15, 2.485830e-15, 2.336480e-15, 5.075224e-15, 4.093211e-15, 2.913330e-15];
dev_single = [2.531964e-15, 2.559791e-15, 2.742776e-15, 2.680976e-15, 2.826085e-15, 2.258938e-15, 4.691056e-15, 1.249397e-13, 5.853790e-12, 2.078342e-09, 6.736489e-08, 8.466352e-06, 1.675757e-03, 4.959813e-02, NaN];
dev_half = [2.339126e-15, 2.421636e-15, 4.527717e-15, 1.323896e-13, 1.651702e-11, 3.783546e-10, 3.159243e-08, 6.427104e-06, 1.569734e-04, NaN, NaN, NaN, NaN, NaN, NaN];
dev_cholqr2 = [1.665735e-15, 1.777318e-15, 1.224661e-15, 1.337516e-15, 1.554658e-15, 1.665682e-15, 9.091794e-16, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN];
dev_geqrf = [1.130467e-15, 1.342018e-15, 1.123197e-15, 1.454236e-15, 1.015712e-15, 1.121032e-15, 1.117895e-15, 1.127656e-15, 1.457265e-15, 1.558489e-15, 1.010245e-15, 1.449705e-15, 1.564170e-15, 9.241677e-16, 1.123391e-15];

% Relative residual ||A - QR|| / ||A||
res_double = [3.201808e-16, 3.355427e-16, 3.720713e-16, 3.700545e-16, 3.455811e-16, 3.621402e-16, 3.771274e-16, 3.494720e-16, 3.621881e-16, 4.023587e-16, 3.379141e-16, 3.504706e-16, 3.977870e-16, 3.533375e-16, 3.650858e-16];
res_single = [3.301629e-16, 3.398639e-16, 3.399212e-16, 3.480921e-16, 3.623888e-16, 3.657082e-16, 3.377504e-16, 3.386631e-16, 3.946263e-16, 3.492402e-16, 3.512809e-16, 3.667212e-16, 3.926656e-16, 3.537057e-16, NaN];
res_half = [3.287912e-16, 3.476334e-16, 3.511179e-16, 3.536229e-16, 3.532086e-16, 3.532186e-16, 4.090399e-16, 3.609518e-16, 3.437069e-16, NaN, NaN, NaN, NaN, NaN, NaN];
res_cholqr2 = [3.201994e-16, 3.310256e-16, 3.522359e-16, 3.407277e-16, 3.358610e-16, 3.632060e-16, 3.487801e-16, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN];
res_geqrf = [4.888900e-16, 4.216952e-16, 4.361120e-16, 5.384135e-16, 4.124855e-16, 3.624267e-16, 3.931651e-16, 3.979983e-16, 3.350505e-16, 6.013008e-16, 4.832728e-16, 3.988642e-16, 4.562184e-16, 2.871099e-16, 3.095236e-16];

% -----------------------------------------------------------------
% Figure setup
% -----------------------------------------------------------------
close all
fig = figure;
set(gca, 'FontSize', 23, 'LineWidth', 3);
hold on;

lw = 3;
ms = 20;

h1 = plot(cond_A, dev_double,  '-ob', 'DisplayName', 'MRCQR (Double)', ...
    'LineWidth', lw, 'MarkerSize', ms, 'MarkerFaceColor', 'b');
h2 = plot(cond_A, dev_single,  '-^r', 'DisplayName', 'MRCQR (Single)', ...
    'LineWidth', lw, 'MarkerSize', ms, 'MarkerFaceColor', 'r');
h3 = plot(cond_A, dev_half,    '-vm', 'DisplayName', 'MRCQR (Half)', ...
    'LineWidth', lw, 'MarkerSize', ms, 'MarkerFaceColor', 'm');
h4 = plot(cond_A, dev_cholqr2, '-sg', 'DisplayName', 'CholQR2', ...
    'LineWidth', lw, 'MarkerSize', ms, 'MarkerFaceColor', 'g');
h5 = plot(cond_A, dev_geqrf,   '-*k', 'DisplayName', 'geqrf (cuSOLVER)', ...
    'LineWidth', lw, 'MarkerSize', ms);

% Machine epsilon reference line
%yline(eps, '--', '\epsilon_{mach}', 'LineWidth', 2, 'FontSize', 18, ...
%    'HandleVisibility', 'off', 'LabelHorizontalAlignment', 'left');

% -----------------------------------------------------------------
% Axes
% -----------------------------------------------------------------
set(gca, ...
    'XScale',  'log', ...
    'YScale',  'log', ...
    'XTick',   [1e2, 1e4, 1e8, 1e10, 1e15, 1e16], ...
    'YTick',   10.^(-16:2:0), ...
    'FontSize', 23, ...
    'LineWidth', 3);

xlim([1e2, 1e17]);
ylim([1e-16, 1e1]);

%xlabel('\kappa_2(A)', 'FontSize', 25);
xlabel('Condition number of $\mathbf{A}$', 'FontSize', 25, 'Interpreter', 'latex');
ylabel('$\|\mathbf{Q}^{\top}\mathbf{Q} - \mathbf{I}\|_2$', 'FontSize', 23, 'Interpreter', 'latex');

legend('show', 'Location', 'northwest', 'FontSize', 20);

% -----------------------------------------------------------------
% Annotate failures
% -----------------------------------------------------------------
% CholQR2 fails at kappa = 1e9
xline(1e8,  '--', 'Color', [0 0.75 0],   'LineWidth', 2.5, 'HandleVisibility', 'off');
text(1e8,  1e-3, 'CholQR2 fails', 'FontSize', 22, ...
    'Color', [0 0.75 0],  'VerticalAlignment', 'bottom');
% MRCQR (Half) fails at kappa = 1e10
xline(1e10, '--', 'Color', [0.85 0 0.85], 'LineWidth', 2.5, 'HandleVisibility', 'off');
text(1e10, 2e-1, 'MRCQR (Half) fails', 'FontSize', 22, ...
    'Color', [0.85 0 0.85], 'VerticalAlignment', 'bottom');
% MRCQR (Single) fails at kappa = 1e15
xline(1e15, '--', 'Color', [0.80 0 0], 'LineWidth', 2.5, 'HandleVisibility', 'off');
text(1e14, 1e-6, 'MRCQR \newline(Single) fails', 'FontSize', 22, ...
    'Color', [0.80 0 0], 'VerticalAlignment', 'bottom');

% -----------------------------------------------------------------
% Save EPS  (set size first, then drawnow to lock layout for arrow coords)
% -----------------------------------------------------------------
set(fig, 'Units', 'inches', 'Position', [0 0 10 7]);
set(fig, 'PaperUnits', 'inches', 'PaperSize', [10 7], 'PaperPosition', [0 0 10 7]);
set(gca, 'LooseInset', get(gca, 'TightInset') + [0 0 0 0.1]);
drawnow;

% Helper: log-scale data coords → normalised figure coords
d2n = @(ax,xd,yd) [ ...
    ax.Position(1) + ax.Position(3)*(log10(xd)-log10(ax.XLim(1)))/(log10(ax.XLim(2))-log10(ax.XLim(1))), ...
    ax.Position(2) + ax.Position(4)*(log10(yd)-log10(ax.YLim(1)))/(log10(ax.YLim(2))-log10(ax.YLim(1)))];

% Right-pointing arrow below 'CholQR2 fails' text  (green, y=1e-3)
p = d2n(gca, 1e8,  3e-4);  q = d2n(gca, 1e11, 3e-4);
annotation('arrow',[p(1) q(1)],[p(2) q(2)], ...
    'Color',[0 0.75 0],'LineWidth',2.5,'HeadWidth',14,'HeadLength',14);

% Right-pointing arrow below 'MRCQR (Half) fails' text  (magenta)
p = d2n(gca, 1e10, 5.5e-2);  q = d2n(gca, 1e13, 5.5e-2);
annotation('arrow',[p(1) q(1)],[p(2) q(2)], ...
    'Color',[0.85 0 0.85],'LineWidth',2.5,'HeadWidth',14,'HeadLength',14);

% Right-pointing arrow below 'MRCQR (Single) fails' text  (red)
p = d2n(gca, 1e15, 1e-7);  q = d2n(gca, 1e17, 1e-7);
annotation('arrow',[p(1) q(1)],[p(2) q(2)], ...
    'Color',[0.80 0 0],'LineWidth',2.5,'HeadWidth',14,'HeadLength',14);

print(fig, 'accuracy_vs_cond.eps', '-depsc', '-r300');
fprintf('Saved: accuracy_vs_cond.eps\n');

%% =================================================================
% Figure 2: Relative residual ||A - QR|| / ||A||
% =================================================================
fig2 = figure;
set(gca, 'FontSize', 23, 'LineWidth', 3);
hold on;

plot(cond_A, res_double,  '-ob', 'DisplayName', 'MRCQR (Double)', ...
    'LineWidth', lw, 'MarkerSize', ms, 'MarkerFaceColor', 'b');
plot(cond_A, res_single,  '-^r', 'DisplayName', 'MRCQR (Single)', ...
    'LineWidth', lw, 'MarkerSize', ms, 'MarkerFaceColor', 'r');
plot(cond_A, res_half,    '-vm', 'DisplayName', 'MRCQR (Half)', ...
    'LineWidth', lw, 'MarkerSize', ms, 'MarkerFaceColor', 'm');
plot(cond_A, res_cholqr2, '-sg', 'DisplayName', 'CholQR2', ...
    'LineWidth', lw, 'MarkerSize', ms, 'MarkerFaceColor', 'g');
plot(cond_A, res_geqrf,   '-*k', 'DisplayName', 'geqrf (cuSOLVER)', ...
    'LineWidth', lw, 'MarkerSize', ms);

% Annotate failures
xline(1e8,  '--', 'Color', [0 0.75 0],    'LineWidth', 2.5, 'HandleVisibility', 'off');
text(1e8,  4e-15, 'CholQR2 fails', 'FontSize', 22, ...
    'Color', [0 0.75 0],   'VerticalAlignment', 'bottom');
xline(1e10, '--', 'Color', [0.85 0 0.85], 'LineWidth', 2.5, 'HandleVisibility', 'off');
text(1e10, 2e-15, 'MRCQR (Half) fails', 'FontSize', 22, ...
    'Color', [0.85 0 0.85],  'VerticalAlignment', 'bottom');
xline(1e15, '--', 'Color', [0.80 0 0], 'LineWidth', 2.5, 'HandleVisibility', 'off');
text(1e15, 1e-15, 'MRCQR (Single) fails', 'FontSize', 22, ...
    'Color', [0.80 0 0], 'VerticalAlignment', 'bottom');

set(gca, ...
    'XScale',  'log', ...
    'YScale',  'log', ...
    'XTick',   [1e2, 1e8, 1e10, 1e15, 1e16], ...
    'YTick',   10.^(-16:1:-14), ...
    'FontSize', 23, ...
    'LineWidth', 3);

xlim([1e2, 1e17]);
ylim([1e-16, 1e-14]);

xlabel('Condition number of $\mathbf{A}$', 'FontSize', 25, 'Interpreter', 'latex');
ylabel('$\|\mathbf{A} - \mathbf{Q}\mathbf{R}\|_F / \|\mathbf{A}\|_F$', ...
    'FontSize', 23, 'Interpreter', 'latex');

legend('show', 'Location', 'northwest', 'FontSize', 20);

set(fig2, 'Units', 'inches', 'Position', [0 0 10 7]);
set(fig2, 'PaperUnits', 'inches', 'PaperSize', [10 7], 'PaperPosition', [0 0 10 7]);
set(gca, 'LooseInset', get(gca, 'TightInset') + [0 0 0 0.1]);
drawnow;

% Right-pointing arrow below 'CholQR2 fails' text  (green, y=1e-15)
p = d2n(gca, 1e8,  3.5e-15);  q = d2n(gca, 1e11, 3.5e-15);
annotation('arrow',[p(1) q(1)],[p(2) q(2)], ...
    'Color',[0 0.75 0],'LineWidth',2.5,'HeadWidth',14,'HeadLength',14);

% Right-pointing arrow below 'MRCQR (Half) fails' text  (magenta)
p = d2n(gca, 1e10, 1.5e-15);  q = d2n(gca, 1e14, 1.5e-15);
annotation('arrow',[p(1) q(1)],[p(2) q(2)], ...
    'Color',[0.85 0 0.85],'LineWidth',2.5,'HeadWidth',14,'HeadLength',14);

% Right-pointing arrow below 'MRCQR (Single) fails' text  (red)
p = d2n(gca, 1e15, 5e-16);  q = d2n(gca, 1e16, 5e-16);
annotation('arrow',[p(1) q(1)],[p(2) q(2)], ...
    'Color',[0.80 0 0],'LineWidth',2.5,'HeadWidth',14,'HeadLength',14);

print(fig2, 'residual_vs_cond.eps', '-depsc', '-r300');
fprintf('Saved: residual_vs_cond.eps\n');
