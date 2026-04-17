# Fresh Meat Freshness Scan + Traceability

Repo nay chua dataset phan loai do tuoi thit theo moc thoi gian va bo ma mau de ban dung thanh ung dung quet anh.

## 1) Cai dat

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Train model (bat buoc 1 lan)

```bash
python -m app.train \
  --train-dir train \
  --val-dir val \
  --epochs 5 \
  --batch-size 32 \
  --save-path weights/freshness_resnet18.pt
```

Sau khi train xong, ban se co file model: `weights/freshness_resnet18.pt`.

## 3) Chay API quet anh

```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
```

Kiem tra health:

```bash
curl http://127.0.0.1:8000/health
```

## 4) Quet anh va tao trace

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -F "image=@test/hour_1/Nac3HPM197\ \(31\)_aug2.jpg" \
  -F "product_id=SP001" \
  -F "batch_id=LO20260417"
```

Ket qua tra ve:
- `predicted_label`: nhan do tuoi (`begin`, `hour_1`, `hour_2_3`, `hour_4_5_6`, `hour_7_8_9`, `end`)
- `confidence`: do tin cay
- `freshness_score`: diem 0-100
- `stage_hours`: moc gio uoc tinh
- `description`: mo ta chat luong
- `trace_id`: ma truy xuat

## 5) Truy xuat lai theo trace_id

```bash
curl http://127.0.0.1:8000/trace/<trace_id>
```

Du lieu truy xuat duoc luu trong SQLite: `storage/traceability.db`.

## Cau truc code

- `app/train.py`: train classifier ResNet18
- `app/infer.py`: suy luan tu anh dau vao
- `app/api.py`: REST API scan + traceability
- `app/trace_store.py`: luu/lay lich su truy xuat
- `app/labels.py`: quy doi nhan -> diem tuoi + mo ta

## Luu y

- Repo nay chua model pretrain, nen ban can train truoc khi goi `/predict`.
- Neu muon deploy mobile app, ban co the goi API nay tu Flutter/React Native sau khi quet camera.
