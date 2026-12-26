% make_figure.m -- 1D validation and temporal convergence (current circuit), 14 Dec 2026.
% No text is drawn by MATLAB; all text comes from out/Fig_1D_validation_overpic.tex (qfig.sty, 9 pt).
% Data: data/*.csv, copied by ../00_results/prepare_results_data.py from the current-circuit 1D rerun
% (RCC 13463732, 6 Dec 2026). Run: matlab -batch "make_figure" from this folder.
clear; close all;
here = fileparts(mfilename('fullpath')); if isempty(here), here = pwd; end
addpath(fullfile(here, '..', '00_kit', 'matlab'));
D = fullfile(here, 'data'); O = fullfile(here, 'out'); if ~exist(O, 'dir'), mkdir(O); end
S = fk_style(); c = S.c; grey = [0.55 0.55 0.55];
rd = @(f) readtable(fullfile(D, f), 'TextType', 'string', 'Delimiter', ',');
name = 'Fig_1D_validation';
L = @(ls, col, mk, mfc, txt) struct('ls', ls, 'color', col, 'marker', mk, 'mfc', mfc, 'txt', txt);

m = struct('left', 1.65, 'right', 0.10, 'bottom', 0.95, 'top', 1.00, 'hgap', 1.75, 'vgap', 1.90);
W = 8.6; H = 9.1; [f, ax] = fk_layout(W, H, 2, 2, m);
% legend row for panel (a); panel (b) has its own keys in the same reference colors
ov = axes(f, 'Units', 'centimeters', 'Position', [0 0 W H], 'Visible', 'off');
Lt = [fk_legend(ov, L('', c.blue, 'o', c.blue, 'Quantum'), 0.45, H - 0.20, S, 1), ...
      fk_legend(ov, L('-', c.red, '', 'none', 'DOP853'), 2.60, H - 0.20, S, 1), ...
      fk_legend(ov, L('--', c.black, '', 'none', 'Classical (Strang)'), 4.95, H - 0.20, S, 1)];

% ---- (a) field at T = 1, n_q = 4 ----
A = rd('A_solution_nq4.csv'); x = [A.x; 1]; per = @(v) [v; v(1)];
a = ax(1, 1);
plot(a, x, per(A.u_dop853), '-', 'Color', c.red, 'LineWidth', 1.6);
plot(a, x, per(A.u_matched), '--', 'Color', c.black, 'LineWidth', 0.8);
plot(a, A.x, A.u_quantum, 'o', 'Color', c.blue, 'MarkerFaceColor', c.blue, 'MarkerSize', S.ms - 0.5);
set(a, 'XLim', [0 1], 'XTick', 0:0.5:1, 'YLim', [-0.12 0.36], 'YTick', 0:0.1:0.3);
La = Lt;

% ---- (b) pointwise error against DOP853 and against the matched classical Strang split-step reference ----
b = ax(1, 2); set(b, 'YScale', 'log');
plot(b, A.x, abs(A.u_quantum - A.u_dop853), '-o', 'Color', c.red, 'MarkerFaceColor', c.red, 'MarkerSize', S.ms - 0.5);
plot(b, A.x, abs(A.u_quantum - A.u_matched), '--s', 'Color', c.black, 'MarkerFaceColor', 'w', 'MarkerSize', S.ms - 0.5);
set(b, 'XLim', [0 1], 'XTick', 0:0.5:1, 'YLim', [1e-9 1e-2], 'YTick', 10 .^ (-8:3:-2));
Lb = fk_legend(b, [L('-', c.red, 'o', c.red, 'vs DOP853'), L('--', c.black, 's', 'w', 'vs Strang')], 0.08, b.Position(4) - 0.24, S, 1);

% ---- (c), (d) temporal convergence and Richardson, n_q = 4 and 5 ----
for k = 1:2
    nq = 3 + k; g = ax(2, k); set(g, 'XScale', 'log', 'YScale', 'log');
    C = rd(sprintf('B_convergence_nq%d.csv', nq)); Rr = rd(sprintf('B_richardson_nq%d.csv', nq));
    plot(g, C.dt, C.L2_err, '-o', 'Color', c.blue, 'MarkerFaceColor', c.blue);
    plot(g, Rr.dt_fine, Rr.L2_err_richardson, '--s', 'Color', c.green, 'MarkerFaceColor', c.green);
    xg = [1e-3 1.2e-2];
    plot(g, xg, 0.25 * C.L2_err(end) * (xg / C.dt(end)) .^ 2, '-', 'Color', grey, 'LineWidth', 0.7);
    plot(g, xg, 0.25 * Rr.L2_err_richardson(end) * (xg / Rr.dt_fine(end)) .^ 4, '-', 'Color', grey, 'LineWidth', 0.7);
    set(g, 'XLim', [8e-4 1.5e-2], 'XTick', [1e-3 1e-2], 'YLim', [1e-10 1e-1], 'YTick', 10 .^ (-10:3:-1));
end
% legend row above panels (c), (d)
p = ax(2, 1).Position; y2 = p(2) + p(4) + 0.80;
Lg = [fk_legend(ov, L('-', c.blue, 'o', c.blue, 'base scheme'), 0.45, y2, S, 1), ...
      fk_legend(ov, L('--', c.green, 's', c.green, 'Richardson'), 3.35, y2, S, 1), ...
      fk_legend(ov, L('-', grey, '', 'none', 'slopes 2, 4'), 5.95, y2, S, 1)];

P = struct('ax', {a, b, ax(2, 1), ax(2, 2)}, ...
    'xlabel', {'$x$', '$x$', '$\Delta t$', '$\Delta t$'}, ...
    'ylabel', {'$u(x,T)$', '$|u_q-u_{\rm ref}|$', '$L_2$ error', '$L_2$ error'}, ...
    'panel', {'a', 'b', 'c', 'd'}, 'xtl', {[], [], [], []}, 'ytl', {[], [], [], []}, ...
    'leg', {La, Lb, Lg, []});
fk_export(f, O, name, P, S, {});
close(f);

X = fullfile(D, [name '_data.xlsx']); if exist(X, 'file'), delete(X); end
writetable(A, X, 'Sheet', 'a_b_field_nq4');
writetable([rd('B_convergence_nq4.csv'); rd('B_convergence_nq5.csv')], X, 'Sheet', 'c_d_convergence');
writetable([rd('B_richardson_nq4.csv'); rd('B_richardson_nq5.csv')], X, 'Sheet', 'c_d_richardson');
disp('done');
