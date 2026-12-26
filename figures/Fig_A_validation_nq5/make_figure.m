% make_figure.m -- appendix: 1D validation at n_q = 5 (current circuit), 14 Dec 2026.
% No text is drawn by MATLAB; all text comes from out/Fig_A_validation_nq5_overpic.tex (qfig.sty, 9 pt).
% Data: data/A_solution_nq5.csv, copied by ../00_results/prepare_appendix_data.py from the current-circuit 1D rerun
% (RCC 13463732, 6 Dec 2026). Run: matlab -batch "make_figure" from this folder.
clear; close all;
here = fileparts(mfilename('fullpath')); if isempty(here), here = pwd; end
addpath(fullfile(here, '..', '00_kit', 'matlab'));
D = fullfile(here, 'data'); O = fullfile(here, 'out'); if ~exist(O, 'dir'), mkdir(O); end
S = fk_style(); c = S.c;
rd = @(f) readtable(fullfile(D, f), 'TextType', 'string', 'Delimiter', ',');
name = 'Fig_A_validation_nq5';

m = struct('left', 1.65, 'right', 0.10, 'bottom', 0.95, 'top', 1.00, 'hgap', 1.75, 'vgap', 1.45);
L = @(ls, col, mk, mfc, txt) struct('ls', ls, 'color', col, 'marker', mk, 'mfc', mfc, 'txt', txt);
W = 8.6; H = 4.65; [f, ax] = fk_layout(W, H, 1, 2, m);
% legend row for panel (a); panel (b) has its own keys in the same reference colors
ov = axes(f, 'Units', 'centimeters', 'Position', [0 0 W H], 'Visible', 'off');
Lt = [fk_legend(ov, L('', c.blue, 'o', c.blue, 'Quantum'), 0.45, H - 0.20, S, 1), ...
      fk_legend(ov, L('-', c.red, '', 'none', 'DOP853'), 2.60, H - 0.20, S, 1), ...
      fk_legend(ov, L('--', c.black, '', 'none', 'Classical (Strang)'), 4.95, H - 0.20, S, 1)];

% ---- (a) field at T = 1, n_q = 5 ----
A = rd('A_solution_nq5.csv'); x = [A.x; 1]; per = @(v) [v; v(1)];
a = ax(1, 1);
plot(a, x, per(A.u_dop853), '-', 'Color', c.red, 'LineWidth', 1.6);
plot(a, x, per(A.u_matched), '--', 'Color', c.black, 'LineWidth', 0.8);
plot(a, A.x, A.u_quantum, 'o', 'Color', c.blue, 'MarkerFaceColor', c.blue, 'MarkerSize', S.ms - 1);
set(a, 'XLim', [0 1], 'XTick', 0:0.5:1, 'YLim', [-0.1 0.25], 'YTick', 0:0.1:0.2);

% ---- (b) pointwise error against DOP853 and against the matched reference ----
b = ax(1, 2); set(b, 'YScale', 'log');
plot(b, A.x, abs(A.u_quantum - A.u_dop853), '-o', 'Color', c.red, 'MarkerFaceColor', c.red, 'MarkerSize', S.ms - 1);
plot(b, A.x, abs(A.u_quantum - A.u_matched), '--s', 'Color', c.black, 'MarkerFaceColor', 'w', 'MarkerSize', S.ms - 1);
set(b, 'XLim', [0 1], 'XTick', 0:0.5:1, 'YLim', [1e-7 1e-3], 'YTick', 10 .^ (-7:2:-3));
Lb = fk_legend(b, [L('-', c.red, 'o', c.red, 'vs DOP853'), L('--', c.black, 's', 'w', 'vs Strang')], 0.08, b.Position(4) - 0.24, S, 1);

P = struct('ax', {a, b}, 'xlabel', {'$x$', '$x$'}, 'ylabel', {'$u(x,T)$', '$|u_q-u_{\rm ref}|$'}, ...
    'panel', {'a', 'b'}, 'xtl', {[], []}, 'ytl', {[], []}, 'leg', {Lt, Lb});
fk_export(f, O, name, P, S, {});
X = fullfile(D, [name '_data.xlsx']); if exist(X, 'file'), delete(X); end
writetable(A, X, 'Sheet', 'a_b_field_nq5');
disp('done');
