import numpy as np
from scipy import ndimage as nd
from PIL import Image

NAMES = ['background', 'open', 'short', 'mousebite', 'spur', 'pin hole', 'spurious copper']


def read(source):
    with Image.open(source) as im:
        if im.size != (640, 640):
            raise ValueError('Both images must be 640 × 640.')
        return np.asarray(im.convert('L'))


def proposals(ref, test):
    a, b = ref > 127, test > 127
    # Ignore small shifts along the reference trace edges.
    missing = nd.minimum_filter(a, 5) & ~b
    extra = ~nd.maximum_filter(a, 5) & b
    delta = missing | extra
    labels, count = nd.label(nd.maximum_filter(delta, 9))
    if count > 500:
        raise ValueError('Too many differences. Check alignment.')
    boxes, features = [], []
    for y, x in nd.find_objects(labels):
        w, h = x.stop-x.start, y.stop-y.start
        area = delta[y, x].sum()
        if area < 12 or max(w, h) > 160:
            continue
        boxes.append([x.start, y.start, x.stop, y.stop])
        row = [w, h, area, area/(w*h), extra[y, x].sum()/area]
        for margin in (0, 10):
            crop = np.s_[max(0,y.start-margin):y.stop+margin,
                         max(0,x.start-margin):x.stop+margin]
            for mask in (a, b):
                patch = mask[crop]
                row.extend([patch.mean(), nd.label(patch)[1], nd.label(~patch)[1]])
                pooled = Image.fromarray(patch.astype('uint8')*255).resize((6,6), Image.Resampling.BOX)
                row.extend(np.asarray(pooled).ravel())
        features.append(row)
    return np.array(boxes, dtype=float).reshape(-1,4), features


def iou(box, others):
    size = np.maximum(0, np.minimum(box[2:], others[:,2:])-np.maximum(box[:2], others[:,:2]))
    inter = size.prod(axis=1)
    return inter / (np.prod(box[2:]-box[:2]) + (others[:,2:]-others[:,:2]).prod(axis=1)-inter)


def detect(model, ref, test, threshold=.5):
    boxes, rows = proposals(ref, test)
    if not rows:
        return []
    classifier, regression = model
    scores = classifier.predict_proba(rows)[:,1:]
    boxes = np.clip(np.round(boxes + regression.predict(rows)),0,640).astype(int)
    results = []
    for i in scores.max(axis=1).argsort()[::-1]:
        score = float(scores[i].max())
        if score < threshold:
            break
        if results and iou(boxes[i], np.array([r['box'] for r in results])).max() > .35:
            continue
        results.append(dict(box=boxes[i].tolist(), label=NAMES[1+scores[i].argmax()], score=score))
    return results
