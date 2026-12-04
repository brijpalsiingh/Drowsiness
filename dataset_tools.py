"""Local image indexing and leakage-aware dataset preparation"""
import csv
import hashlib
import json
import re
from pathlib import Path
from collections import Counter
from itertools import combinations
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from config import MANIFESTS
from eye_labels import CLASSES, CLASS_ALIASES, DISPLAY_LABELS

EXTENSIONS = {'.png','.jpg','.jpeg','.bmp','.webp','.pgm','.tif','.tiff'}
MRL_PATTERN = re.compile(r'^(s\d+)_\d+_[01]_[01]_([01])_[012]_[01]_(?:0[123]|[123])$', re.I)
PARTITIONS = {'train':'train','training':'train','val':'val','valid':'val','validation':'val','test':'test','testing':'test'}
CONTAINERS = {'processed','unprocessed','data','images','dataset','datasets'}
UNKNOWN = '_unknown_subject_'
# User-facing aliases; preserve model class indices and existing manifests.

def display_label(label):
    return DISPLAY_LABELS.get(label, label)

def display_counts(rows):
    return {display_label(label): n for label,n in counts(rows).items()}


def read_image_index(root, allow_empty=False):
    """Recognize MRL metadata, class folders (including the selected root), and split folders.
    Processed/Unprocessed are containers, NEVER eye-state labels.
    For directory-based subject IDs select the parent of subject/session/class folders.
    """
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        if allow_empty:
            return [], 0
        raise ValueError(f'Dataset directory does not exist: {root}')
    rows, rejected = [], 0
    prefix = []
    # Recognize a selected class or partition and its immediate split parent.
    if root.name.lower() in CLASS_ALIASES:
        prefix = [root.name.lower()]
        if root.parent.name.lower() in PARTITIONS:
            prefix.insert(0,root.parent.name.lower())
    elif root.name.lower() in PARTITIONS:
        prefix = [root.name.lower()]
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        parts = prefix + [p.lower() for p in path.relative_to(root).parts[:-1]]
        classes = [i for i,n in enumerate(parts) if n in CLASS_ALIASES]
        partitions = {PARTITIONS[n] for n in parts if n in PARTITIONS}
        if len(partitions)>1:
            raise ValueError(f'Conflicting split folders: {path}')
        partition = next(iter(partitions), '')
        match = MRL_PATTERN.fullmatch(path.stem)
        folder_label = CLASS_ALIASES[parts[classes[-1]]] if classes else None
        if match:
            subject = match.group(1).lower()
            label = 'Open' if match.group(2)=='1' else 'Closed'
            if folder_label and folder_label != label:
                raise ValueError(f'MRL label disagrees with folder label: {path}')
        elif folder_label:
            label = folder_label
            groups = [n for n in parts[:classes[-1]] if n not in PARTITIONS and n not in CONTAINERS]
            # Explicit subject/session/class or subject/class layout, not train/class.
            subject = groups[0] if groups else UNKNOWN
        else:
            rejected += 1
            continue
        rows.append({'path':str(path.resolve()), 'label':label, 'subject':subject, 'partition':partition})
    if not rows and not allow_empty:
        raise ValueError(f'No labeled images found in {root}. Use Awake/Sleepy (or Open/Closed) folders or original MRL filenames.')
    return rows, rejected


def counts(rows):
    totals = Counter(row['label'] for row in rows)
    return {label: totals[label] for label in CLASSES}


def require_both(rows, name):
    missing = [label for label,n in counts(rows).items() if n == 0]
    if missing:
        raise ValueError(f'{name} missing {", ".join(display_label(x) for x in missing)} eye images. Counts: {display_counts(rows)}. '
                         'Add correctly labeled images; do not copy test images into training.')


def validate_splits(result, strict=False):
    for name, rows in result.items():
        require_both(rows, name)
    for (a, left), (b, right) in combinations(result.items(), 2):
        if {x['path'] for x in left} & {x['path'] for x in right}:
            raise ValueError(f'Image paths overlap between {a} and {b}.')
        ls = {x['subject'] for x in left} - {UNKNOWN}
        rs = {x['subject'] for x in right} - {UNKNOWN}
        if ls & rs:
            raise ValueError(f'Known subjects overlap between {a} and {b}: {sorted(ls & rs)}')
        if strict and any(x['subject']==UNKNOWN for x in left+right):
            raise ValueError('Unknown subject identity: use original MRL or grouped participant folders.')
    return result


def split_index(rows, seed=42):
    require_both(rows, 'Combined dataset')
    if any(r['subject']==UNKNOWN for r in rows):
        raise ValueError('Some images have no subject ID. Select original MRL/grouped participant data, '
                         'or choose Publisher train/test mode if the dataset already has separate splits.')
    groups = [r['subject'] for r in rows]
    if len(set(groups)) < 6:
        raise ValueError(f'Need at least 6 distinct subjects; found {len(set(groups))}. '
                         'Use different consenting participants, not different sessions of the same person.')
    # Try deterministic alternative group draws to find both classes in every partition.
    for tr, hold_idx in GroupShuffleSplit(n_splits=100,test_size=.30,random_state=seed).split(rows,groups=groups):
        hold = [rows[i] for i in hold_idx]
        for va, te in GroupShuffleSplit(n_splits=5,test_size=.5,random_state=seed+1).split(hold,groups=[r['subject'] for r in hold]):
            result = {'train':[rows[i] for i in tr], 'val':[hold[i] for i in va], 'test':[hold[i] for i in te]}
            if all(all(counts(v).values()) for v in result.values()):
                return validate_splits(result, strict=True)
    raise ValueError('Cannot find subject-disjoint splits containing both classes. Collect both classes from more participants.')


def publisher_split(rows, seed=42):
    """Preserve publisher test (and validation if provided). Unknown identities cannot be certified."""
    if any(not r['partition'] for r in rows):
        raise ValueError('Publisher mode requires explicit train/test folders for all sources. '
                         'Use grouped mode for unpartitioned webcam images.')
    result = {k:[r for r in rows if r['partition']==k] for k in ('train','val','test')}
    require_both(result['train'], 'Publisher training set')
    require_both(result['test'], 'Publisher test set')
    if not result['val']:
        train = result['train']
        known = [r for r in train if r['subject']!=UNKNOWN]
        if known:
            # Group known participants; keep unknown images in training when mixed.
            groups = [r['subject'] for r in known]
            if len(set(groups)) < 2:
                raise ValueError('Need at least two identifiable training participants to create a group-disjoint validation split.')
            for ti, vi in GroupShuffleSplit(n_splits=100,test_size=.1765,random_state=seed).split(known,groups=groups):
                a = [known[i] for i in ti] + [r for r in train if r['subject']==UNKNOWN]
                b = [known[i] for i in vi]
                if all(counts(a).values()) and all(counts(b).values()):
                    result['train'],result['val']=a,b
                    break
            else:
                raise ValueError('Cannot create validation with both classes from separate known participants.')
        else:
            try:
                result['train'],result['val'] = train_test_split(train,test_size=.1765,random_state=seed,
                                                               stratify=[r['label'] for r in train])
            except ValueError as e:
                raise ValueError(f'Not enough training images for stratified validation: {e}') from e
    return validate_splits(result)


def prepare_sources(sources, seed=42, mode='grouped', audit_path=None):
    if mode not in ('grouped','publisher'):
        raise ValueError('Unknown split mode')
    if not 0 <= seed < 2**32-1:
        raise ValueError('Seed must be between 0 and 4294967294.')
    unique, warnings, rejected = {}, [], 0
    for source in sources:
        rows, rej = read_image_index(source, allow_empty=True)
        rejected += rej
        if not rows:
            warnings.append(f'Skipped empty/unlabeled source: {source}')
        for r in rows:
            old=unique.get(r['path'])
            if old and old != r:
                raise ValueError(f'Overlapping source selections give inconsistent metadata: {r["path"]}. Select the common parent only.')
            unique[r['path']]=r
    if not unique:
        raise ValueError('No labeled images found in any source. Select a parent containing Awake/Sleepy (or Open/Closed) or original MRL files. '+ ' | '.join(warnings))
    rows=list(unique.values())
    require_both(rows,'Combined dataset')
    # Group all exact-byte matches before deciding which copies are usable.
    # Never retain the first member of a group whose metadata conflicts.
    hashes, cleaned, duplicates, conflicts = {}, [], 0, 0
    audit = []
    for r in rows:
        try:
            with Image.open(r['path']) as image:image.verify()
            digest=hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()
        except (OSError,ValueError) as exc:
            raise ValueError(f'Unreadable image: {r["path"]}: {exc}') from exc
        hashes.setdefault(digest, []).append(r)
    for digest, group in hashes.items():
        reasons=[]
        if len({r['label'] for r in group})>1:reasons.append('conflicting eye labels')
        if len({r['subject'] for r in group})>1:reasons.append('conflicting subject IDs')
        if mode=='publisher' and len({r['partition'] for r in group})>1:
            reasons.append('cross-partition duplicate')
        if reasons:
            conflicts+=len(group)
            for r in group:
                audit.append({'sha256':digest,'action':'excluded','reason':'; '.join(reasons),**r})
            continue
        cleaned.append(group[0])
        if len(group)>1:
            duplicates+=len(group)-1
            for i,r in enumerate(group):
                audit.append({'sha256':digest,'action':'kept' if i==0 else 'excluded',
                              'reason':'same-metadata duplicate',**r})
    if audit_path is not None:
        audit_path=Path(audit_path)
        audit_path.parent.mkdir(parents=True,exist_ok=True)
        with audit_path.open('w',newline='',encoding='utf-8-sig') as fp:
            writer=csv.DictWriter(fp,fieldnames=['sha256','action','reason','path','label','subject','partition'])
            writer.writeheader();writer.writerows(audit)
    if conflicts:
        warnings.append(f'Excluded {conflicts} images in conflicting duplicate groups (all copies). Original files unchanged.')
        if mode=='publisher':warnings.append('Publisher test is filtered for duplicate integrity; report the exclusions.')
    if audit and audit_path is not None:
        warnings.append(f'Duplicate audit: {audit_path}')
    rows=cleaned
    try:
        require_both(rows,'Dataset after duplicate cleaning')
    except ValueError as exc:
        raise ValueError(str(exc)+(f' Review duplicate audit: {audit_path}' if audit and audit_path else '')) from exc
    duplicates+=conflicts
    if mode=='publisher':
        result=publisher_split(rows,seed)
        if any(r['subject']==UNKNOWN for r in rows):
            warnings.append('Subject independence UNVERIFIED: some identities are unknown; image-level validation may share participants.')
    else:
        if any(r['partition'] for r in rows):
            warnings.append('Existing folder splits are being rebuilt by subject, including original test files.')
        result=split_index(rows,seed)
    return result, warnings, rejected, duplicates


def manifest_signature(directory=MANIFESTS):
    """Identify the exact manifest versions used for a model (not image-content integrity)."""
    h=hashlib.sha256()
    for name in ('train','val','test'):
        path=Path(directory)/f'{name}.csv'
        if not path.is_file():
            raise FileNotFoundError(f'Missing split {path}. Prepare your dataset first.')
        h.update(name.encode());h.update(path.read_bytes())
    return h.hexdigest()

def write_manifests(splits, directory=MANIFESTS, metadata=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, partition in splits.items():
        path = directory / f'{name}.csv'
        with path.open('w', newline='', encoding='utf-8') as fp:
            writer = csv.DictWriter(fp, fieldnames=['path','label','subject'])
            writer.writeheader()
            writer.writerows({k: row[k] for k in ('path','label','subject')} for row in partition)
        paths[name] = path
    (directory/'split_metadata.json').write_text(json.dumps(metadata or {},indent=2),encoding='utf-8')
    return paths

def split_metadata(directory=MANIFESTS):
    path=Path(directory)/'split_metadata.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}

def read_manifest(name, directory=MANIFESTS):
    path = Path(directory) / f'{name}.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Missing split {path}. Prepare your dataset first.')
    with path.open('r', newline='', encoding='utf-8') as fp:
        rows = list(csv.DictReader(fp))
    if not rows:
        raise ValueError(f'Empty manifest: {path}')
    invalid = sorted({str(row.get('label')) for row in rows if row.get('label') not in CLASSES})
    if invalid:
        raise ValueError(f'Incompatible manifest labels: {invalid}. Prepare the dataset again using Awake/Sleepy folders.')
    return rows

class EyeImageDataset:
    def __init__(self, rows, transform):
        self.rows = list(rows)
        self.transform = transform
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        from PIL import Image
        row = self.rows[index]
        with Image.open(row['path']) as source:
            image = source.convert('RGB')
        return self.transform(image), CLASSES.index(row['label'])
