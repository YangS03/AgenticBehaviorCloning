"""Layout of aspect-preserving camera views on an even-sized overview frame."""


def _tile_spans(length, weights):
    """Partition an even length proportionally, on chroma boundaries."""
    total = sum(weights)
    used = start = 0
    for i, weight in enumerate(weights):
        used += weight
        end = 2 * round(length / 2 * used / total)
        end = min(length - 2 * (len(weights) - i - 1), max(start + 2, end))
        yield start, end - start
        start = end


def tile_layout(sizes, width, height):
    """Fit rig-ordered views in balanced rows or columns; prefer the most visible image area."""
    best = []
    best_score = (0, 0)
    n = len(sizes)
    for columns in (False, True):
        across, depth = (height, width) if columns else (width, height)
        aspects = [h / w if columns else w / h for w, h in sizes]
        for bands in range(1, min(n, depth // 2) + 1):
            count, extra = divmod(n, bands)
            if count + bool(extra) > across // 2:
                continue
            groups = []
            start = 0
            for i in range(bands):
                end = start + count + (i >= bands - extra)
                groups.append(aspects[start:end])
                start = end
            rects = []
            for group, (y, band_h) in zip(groups, _tile_spans(depth, [1 / sum(g) for g in groups])):
                for (x, cell_w), aspect in zip(_tile_spans(across, group), group):
                    w = max(2, round(min(cell_w, band_h * aspect)) // 2 * 2)
                    h = max(2, round(min(band_h, cell_w / aspect)) // 2 * 2)
                    left = x + (cell_w - w) // 4 * 2
                    top = y + (band_h - h) // 4 * 2
                    rects.append((top, left, h, w) if columns else (left, top, w, h))
            areas = [w * h for _, _, w, h in rects]
            score = (sum(areas), min(areas))
            if score > best_score:
                best, best_score = rects, score
    return best
