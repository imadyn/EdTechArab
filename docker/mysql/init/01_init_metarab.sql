-- Initialisation Docker MySQL 8.0 — FiboTri-Tachkil × Metarab
-- Garantit l'encodage utf8mb4 / utf8mb4_bin indispensable aux diacritiques arabes (Tachkīl).
-- Le schéma complet et les données de référence sont créés automatiquement au premier démarrage
-- par backend/db/repository.py (init_db()).

CREATE DATABASE IF NOT EXISTS `metarab`
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_bin;

ALTER DATABASE `metarab`
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_bin;
