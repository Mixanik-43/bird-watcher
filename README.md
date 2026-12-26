# Анализ изображений птиц

1. [Классификация видов птиц с помощью CNN](https://www.kaggle.com/competitions/bird-watcher-cub8)
2. [Ответы на вопросы о птицах на фото с помощью LoRA-дообучения Vision-Language Model.](https://www.kaggle.com/competitions/bird-watcher-yes-no)

<details>
<summary>Ноутбуки и запуск</summary>

1. [ResNet](notebooks/01_resnet.ipynb): классификатор и цикл обучения.
2. [VLM + LoRA](notebooks/02_vlm.ipynb): LoRA-слой, токенизация и вопросы к изображению. В конце — описание птицы, teacher forcing и генерация по токенам.

Заполните TODO и выполните ноутбук целиком.

## Запуск

Python 3.12 и PyTorch:

```bash
pip install -e '.[dev,vlm]'
python scripts/prepare_data.py
```

Либо распакуйте подготовленный набор в `data/cub8`.
В нём 8 видов и 478 фото: 190 train, 48 validation, 240 test.

Для Kaggle включите Internet и GPU и откройте
[ноутбук запуска](notebooks/00_kaggle_validation.ipynb).
Готовый набор можно подключить через Upload input.

[Как добавить свои фотографии](docs/data.md).

</details>

Код — MIT. Условия использования изображений — в [DATA_LICENSE](DATA_LICENSE).
