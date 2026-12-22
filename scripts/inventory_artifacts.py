"""Step 4: Artifact Inventory and Path Integrity Verification."""
import sqlite3
from pathlib import Path

base_dir = Path(".").resolve()
analyses_dir = base_dir / "output" / "analyses"

db_path = Path("instance/dental_nerve.db")
con = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
con.row_factory = sqlite3.Row
cur = con.cursor()

print("============================================================")
print("STEP 4: ARTIFACT INVENTORY")
print("============================================================")

referenced_paths = set()
missing_references = []
valid_references = []
total_referenced_bytes = 0

cur.execute("""
    SELECT a.id as analysis_id, a.storage_dir, a.stored_filename,
           r.overlay_path, r.canal_mask_path, r.tooth_mask_path,
           r.centerline_path, r.distance_path, r.pdf_path,
           r.json_path, r.csv_path
    FROM analyses a
    LEFT JOIN analysis_results r ON a.id = r.analysis_id
""")

rows = cur.fetchall()
for row in rows:
    analysis_id = row['analysis_id']
    storage_dir = base_dir / row['storage_dir'] if row['storage_dir'] else None
    
    # Check original image in storage_dir
    if storage_dir and row['stored_filename']:
        orig_file = storage_dir / row['stored_filename']
        referenced_paths.add(orig_file.resolve())
        if orig_file.exists():
            size = orig_file.stat().st_size
            total_referenced_bytes += size
            valid_references.append((f"analysis {analysis_id} original image", str(orig_file), size))
        else:
            missing_references.append((f"analysis {analysis_id} original image", str(orig_file)))
            
    # Check result artifact paths
    artifact_keys = [
        'overlay_path', 'canal_mask_path', 'tooth_mask_path',
        'centerline_path', 'distance_path', 'pdf_path',
        'json_path', 'csv_path'
    ]
    for key in artifact_keys:
        path_str = row[key]
        if path_str:
            target = base_dir / path_str
            referenced_paths.add(target.resolve())
            if target.exists():
                size = target.stat().st_size
                total_referenced_bytes += size
                valid_references.append((f"analysis {analysis_id} {key}", str(target), size))
            else:
                missing_references.append((f"analysis {analysis_id} {key}", str(target)))

# Now find all physical files under output/analyses/ to detect orphans
all_physical_files = []
if analyses_dir.exists():
    for p in analyses_dir.rglob("*"):
        if p.is_file():
            all_physical_files.append(p.resolve())

orphan_files = []
total_disk_bytes = 0
for p in all_physical_files:
    total_disk_bytes += p.stat().st_size
    if p not in referenced_paths:
        orphan_files.append(p)

print(f"Total Referenced Files: {len(referenced_paths)}")
print(f"Valid References: {len(valid_references)}")
print(f"Missing References: {len(missing_references)}")
print(f"Orphan Files in output/analyses/: {len(orphan_files)}")
print(f"Total Referenced Bytes: {total_referenced_bytes} bytes ({total_referenced_bytes / 1024:.2f} KB)")
print(f"Total Disk Bytes in output/analyses/: {total_disk_bytes} bytes ({total_disk_bytes / 1024:.2f} KB)")

print("\nValid Referenced Artifacts:")
for desc, path, sz in valid_references:
    print(f"  [OK] {desc}: {path} ({sz} bytes)")

if missing_references:
    print("\nWARNING - Missing References:")
    for desc, path in missing_references:
        print(f"  [MISSING] {desc}: {path}")
else:
    print("\nMissing References: NONE (0)")

if orphan_files:
    print("\nOrphan Files:")
    for o in orphan_files:
        print(f"  [ORPHAN] {o}")
else:
    print("Orphan Files: NONE (0)")

con.close()
