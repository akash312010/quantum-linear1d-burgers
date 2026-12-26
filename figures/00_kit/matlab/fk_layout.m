function [f, ax] = fk_layout(W, H, nrow, ncol, m)
%FK_LAYOUT  Figure of W x H cm with an nrow x ncol grid of axes placed in centimetres.
%   [f, ax] = fk_layout(W, H, nrow, ncol, m) with margins m (cm):
%     m.left, m.right, m.bottom, m.top  outer margins (room for tick numbers and axis labels)
%     m.hgap, m.vgap                    gaps between panels (room for the next panel's labels)
%   ax(r, c) is row r from the top, column c from the left. Use W = 8.6 (single column) or
%   W = 17.8 (double column) so overpic text has its printed size.
f = figure('Units', 'centimeters', 'Position', [2 2 W H], 'Color', 'w', 'Visible', 'off', ...
    'PaperUnits', 'centimeters', 'PaperSize', [W H], 'PaperPosition', [0 0 W H]);
pw = (W - m.left - m.right - (ncol - 1) * m.hgap) / ncol;
ph = (H - m.bottom - m.top - (nrow - 1) * m.vgap) / nrow;
ax = gobjects(nrow, ncol);
for r = 1:nrow
    for c = 1:ncol
        x = m.left + (c - 1) * (pw + m.hgap);
        y = H - m.top - r * ph - (r - 1) * m.vgap;
        ax(r, c) = axes(f, 'Units', 'centimeters', 'Position', [x y pw ph]); hold(ax(r, c), 'on');
    end
end
end
