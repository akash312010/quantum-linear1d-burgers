% make_figure.m -- CX share of each circuit block of one step, stacked bars, 1D and 2D, 15 Dec 2026.
% No text is drawn by MATLAB; all text comes from out/Fig_cost_blocks_overpic.tex (qfig.sty, 9 pt).
% Data: data/cost_blocks.csv (compiled Qiskit blocks, category 2; same numbers as the block-count table).
% Run: matlab -batch "make_figure" from this folder.
clear; close all;
here = fileparts(mfilename('fullpath')); if isempty(here), here = pwd; end
addpath(fullfile(here, '..', '00_kit', 'matlab'));
D = fullfile(here, 'data'); O = fullfile(here, 'out'); if ~exist(O, 'dir'), mkdir(O); end
S = fk_style(); c = S.c; name = 'Fig_cost_blocks';
T = readtable(fullfile(D, 'cost_blocks.csv'), 'Delimiter', ',');
W = 8.6; H = 4.9; pc = @(cm) 100 * cm / W;
m = struct('left', 1.35, 'right', 0.15, 'bottom', 1.10, 'top', 0.95, 'hgap', 0.95, 'vgap', 1);
[f, ax] = fk_layout(W, H, 1, 2, m);
col = {c.blue, c.red, [0.416 0.239 0.604]};
for d = 1:2
    s = sortrows(T(T.dim == d, :), 'n'); g = ax(1, d);
    b = bar(g, s.n, [s.advection_pct s.diffusion_pct s.qft_pct], 0.78, 'stacked', 'EdgeColor', 'w', 'LineWidth', 0.5);
    for k = 1:3, b(k).FaceColor = col{k}; end
    set(g, 'XLim', [min(s.n) - 0.6, max(s.n) + 0.6], 'XTick', s.n', 'YLim', [0 100], 'YTick', 0:20:100, 'TickLength', [0 0]);
end
% legend keys above the panels (old figure layout)
oa = axes(f, 'Units', 'centimeters', 'Position', [0 0 W H], 'Visible', 'off', 'XLim', [0 W], 'YLim', [0 H]); hold(oa, 'on');
nm = {'Advection', 'Diffusion', 'QFT'}; x0 = [2.05 4.35 6.55]; y0 = H - 0.24; extra = {};
for k = 1:3
    rectangle(oa, 'Position', [x0(k), y0 - 0.11, 0.42, 0.22], 'FaceColor', col{k}, 'EdgeColor', 'none');
    extra{end + 1} = sprintf('\\qleg{%.2f}{%.2f}{%s}', pc(x0(k) + 0.54), pc(y0), nm{k}); %#ok<SAGROW>
end
P = struct('ax', {ax(1, 1), ax(1, 2)}, 'xlabel', {'$n_q$ (1D)', '$n_q$ per axis (2D)'}, ...
    'ylabel', {'CX gate fraction (\%)', ''}, 'panel', {'a', 'b'}, 'xtl', {[], []}, 'ytl', {[], []}, 'leg', {[], []});
fk_export(f, O, name, P, S, extra); close(f);
X = fullfile(D, [name '_data.xlsx']); if exist(X, 'file'), delete(X); end
writetable(T, X, 'Sheet', 'cx_by_block'); disp('done');
