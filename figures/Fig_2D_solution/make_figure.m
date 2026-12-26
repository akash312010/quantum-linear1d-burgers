% make_figure.m -- 2D solution maps: initial field, circuit at t = 1 and 5, reference at t = 5, and their difference, 15 Dec 2026.
% No text is drawn by MATLAB; all text comes from out/Fig_2D_solution_overpic.tex (qfig.sty, 9 pt).
% Data: data/fields_tg.csv, data/fields_vortex.csv (compiled Qiskit trajectories, category 2, 32 x 32, dt = 0.005).
% Run: matlab -batch "make_figure" from this folder.
clear; close all;
here = fileparts(mfilename('fullpath')); if isempty(here), here = pwd; end
addpath(fullfile(here, '..', '00_kit', 'matlab'));
D = fullfile(here, 'data'); O = fullfile(here, 'out'); if ~exist(O, 'dir'), mkdir(O); end
S = fk_style(); c = S.c; name = 'Fig_2D_solution';
W = 17.8; s = 2.55; H = 7.75; pc = @(cm) 100 * cm / W;
xp = [1.15 4.85 7.60 10.35 14.28]; yp = [H - 0.98 - s, 1.05]; cbx = [1 4 5];     % columns that carry a colour bar
f = figure('Units', 'centimeters', 'Position', [2 2 W H], 'Color', 'w', 'Visible', 'off', ...
    'PaperUnits', 'centimeters', 'PaperSize', [W H], 'PaperPosition', [0 0 W H]);
div = interp1([0 0.5 1], [c.blue; 1 1 1; c.red], linspace(0, 1, 255));
seq = interp1([0 0.5 1], [1 1 1; 0.93 0.60 0.42; c.red * 0.75], linspace(0, 1, 255));
T = {readtable(fullfile(D, 'fields_tg.csv')), readtable(fullfile(D, 'fields_vortex.csv'))};
N = round(sqrt(height(T{1}))); q = @(v) reshape(v, N, N);
um = 0; em = 0; for r = 1:2, um = max([um; abs(T{r}.u_T1); abs(T{r}.u_T5)]); em = max([em; abs(T{r}.diff_T5)]); end
u0m = max(T{1}.u0); ul = ceil(um * 5) / 5; p10 = 10 ^ floor(log10(em)); el = ceil(em / p10) * p10;
lim = {[0 ceil(u0m)], [-ul ul], [-ul ul], [-ul ul], [-el el]};
tick = {[0 ceil(u0m) / 2 ceil(u0m)], [], [], [-ul 0 ul], [-el 0 el]};
ttl = {'initial $u$, $t{=}0$', 'circuit $u$, $t{=}1$', 'circuit $u$, $t{=}5$', 'reference $u$, $t{=}5$', 'difference in $u$, $t{=}5$'};
extra = {}; P = []; let = 'abcdefghij'; row = {' TG', ' vortex'}; vf = {'velocity_tg.csv', 'velocity_vortex.csv'};
for r = 1:2
    F = {q(T{r}.u0), q(T{r}.u_T1), q(T{r}.u_T5), q(T{r}.ref_T5), q(T{r}.diff_T5)};
    for k = 1:5
        a = axes(f, 'Units', 'centimeters', 'Position', [xp(k) yp(r) s s]); hold(a, 'on'); %#ok<LAXES>
        g = ((0:N - 1) + 0.0) / N; imagesc(a, g, g, F{k}'); axis(a, 'xy');                 % F(x, y): x horizontal
        if k == 1, colormap(a, seq); else, colormap(a, div); end
        clim(a, lim{k}); e = 0.5 / N;
        if k == 1                                                                          % velocity minus the mean flow, one length scale for both rows
            V = readtable(fullfile(D, vf{r})); qx = 2:3:N; Z = @(v) v(qx, qx);
            X = q(V.x); Y = q(V.y); A = q(V.Ux_minus_U0); B = q(V.Uy); m = hypot(A, B) < 0.01; A(m) = NaN; B(m) = NaN;
            L = 0.10 / 0.3; h = quiver(a, Z(X) - L * Z(A) / 2, Z(Y) - L * Z(B) / 2, L * Z(A), L * Z(B), 'off', 'Color', [0.25 0.25 0.25], 'LineWidth', 0.5);
            h.MaxHeadSize = 0.6;
        end
        set(a, 'XLim', [-e 1 - e], 'YLim', [-e 1 - e], 'XTick', [0 0.5], 'YTick', [0 0.5], 'Layer', 'top', 'TickLength', [0.02 0.02]);
        xl = ''; yl = ''; yt = {'', ''}; xt = {'', ''};
        if r == 2, xl = '$x$'; xt = {'0', '0.5'}; end
        if k == 1, yl = '$y$'; yt = {'0', '0.5'}; end
        P = [P, struct('ax', a, 'xlabel', xl, 'ylabel', yl, 'panel', '', 'xtl', {xt}, 'ytl', {yt}, 'leg', [])]; %#ok<AGROW>
        extra{end + 1} = sprintf('\\qtxt[lb]{%.2f}{%.2f}{(%s)}', pc(xp(k)), pc(yp(r) + s + 0.10), let(5 * (r - 1) + k));
        if k == 1, extra{end} = [extra{end}(1:end - 1) row{r} '}']; end %#ok<SAGROW>
        if r == 1, extra{end + 1} = sprintf('\\qtxt[b]{%.2f}{%.2f}{%s}', pc(xp(k) + s / 2 - 0.22 * (k == 5)), pc(yp(r) + s + 0.55), ttl{k}); end %#ok<SAGROW>
        if any(cbx == k)
            b = axes(f, 'Units', 'centimeters', 'Position', [xp(k) + s + 0.15, yp(r), 0.22, s]); %#ok<LAXES>
            imagesc(b, [0 1], lim{k}, linspace(lim{k}(1), lim{k}(2), 255)'); axis(b, 'xy');
            if k == 1, colormap(b, seq); else, colormap(b, div); end
            set(b, 'XLim', [0 1], 'YLim', lim{k}, 'XTick', [], 'YTick', tick{k}, 'YTickLabel', {}, 'YAxisLocation', 'right', 'Layer', 'top', 'Box', 'on');
            for v = tick{k}
                if k == 5 && v ~= 0, t = sprintf('%g', round(v / p10)); else, t = sprintf('%g', v); end
                t = strrep(t, '-', '\ensuremath{-}');
                extra{end + 1} = sprintf('\\qtxt[l]{%.2f}{%.2f}{%s}', pc(xp(k) + s + 0.45), pc(yp(r) + s * (v - lim{k}(1)) / diff(lim{k})), t); %#ok<SAGROW>
            end
            if k == 5 && r == 1, extra{end + 1} = sprintf('\\qtxt[rb]{%.2f}{%.2f}{$\\times$\\qsci{10}{%d}}', 99.8, pc(yp(r) + s + 0.22), round(log10(p10))); end %#ok<SAGROW>
        end
    end
end
fk_export(f, O, name, P, S, extra); close(f);
X = fullfile(D, [name '_data.xlsx']); if exist(X, 'file'), delete(X); end
writetable(T{1}, X, 'Sheet', 'taylor_green'); writetable(T{2}, X, 'Sheet', 'vortex');
fprintf('max|u(T)| %.4f, max|difference| %.3e\n', um, em); disp('done');
