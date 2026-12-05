#!/usr/bin/env python3
"""
Eski checkpoint'leri yeni formata çeviren script.
Metadata bilgilerini (input_dim, num_classes, target_len, include_mask) ekler.
"""

import os
import sys

import torch


def update_checkpoint(checkpoint_path: str):
    """Checkpoint'i yükleyip metadata ekleyerek tekrar kaydeder."""

    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint bulunamadı: {checkpoint_path}")
        return False

    print(f"📂 Checkpoint yükleniyor: {checkpoint_path}")

    try:
        # Checkpoint'i yükle
        ckpt = torch.load(checkpoint_path, map_location="cpu")

        # Checkpoint formatını kontrol et
        has_metadata = all(
            key in ckpt for key in ["input_dim", "num_classes", "target_len", "include_mask"]
        )

        if has_metadata:
            print("✅ Checkpoint zaten metadata içeriyor, güncelleme gerekmiyor.")
            return True

        # Metadata ekle
        if "model_state_dict" in ckpt:
            print("📝 'model_state_dict' formatı tespit edildi, metadata ekleniyor...")
            ckpt["input_dim"] = 300
            ckpt["num_classes"] = 226
            ckpt["target_len"] = 50
            ckpt["include_mask"] = True
        elif "model_state" in ckpt:
            print(
                "📝 'model_state' formatı tespit edildi, 'model_state_dict'e dönüştürülüyor ve metadata ekleniyor..."
            )
            # Eski formatı yeniye çevir
            new_ckpt = {
                "model_state_dict": ckpt["model_state"],
                "input_dim": 300,
                "num_classes": 226,
                "target_len": 50,
                "include_mask": True,
            }
            # Diğer anahtarları da koru
            for key in ckpt:
                if key != "model_state" and key not in new_ckpt:
                    new_ckpt[key] = ckpt[key]
            ckpt = new_ckpt
        else:
            # Direkt state_dict formatı - yeni bir dict oluştur
            print("📝 Direkt state_dict formatı tespit edildi, tam checkpoint'e dönüştürülüyor...")
            new_ckpt = {
                "model_state_dict": ckpt,
                "input_dim": 300,
                "num_classes": 226,
                "target_len": 50,
                "include_mask": True,
            }
            ckpt = new_ckpt

        # Backup oluştur
        backup_path = checkpoint_path + ".backup"
        if not os.path.exists(backup_path):
            print(f"💾 Backup oluşturuluyor: {backup_path}")
            torch.save(torch.load(checkpoint_path, map_location="cpu"), backup_path)

        # Güncellenmiş checkpoint'i kaydet
        print(f"💾 Güncellenmiş checkpoint kaydediliyor: {checkpoint_path}")
        torch.save(ckpt, checkpoint_path)

        print("✅ Checkpoint başarıyla güncellendi!")
        return True

    except Exception as e:
        print(f"❌ Hata: {e}")
        return False


if __name__ == "__main__":
    # v3 modelini güncelle
    checkpoint_path = r"c:\Users\seyfcover\PycharmProjects\firstProject\models\autsl_v3_augmented\best_model_v3.pt"

    print("🔧 Checkpoint Güncelleme Script'i\n")
    success = update_checkpoint(checkpoint_path)

    sys.exit(0 if success else 1)
