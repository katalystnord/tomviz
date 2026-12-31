/* This source file is part of the Tomviz project, https://tomviz.org/.
   It is released under the 3-Clause BSD License, see "LICENSE". */

#include "ImageAreaWidget.h"

#include "pipeline/NodePropertiesWidget.h"
#include "pipeline/data/VolumeData.h"

#include <vtkDataArray.h>
#include <vtkImageData.h>

#include <QDialog>
#include <QDialogButtonBox>
#include <QEvent>
#include <QHBoxLayout>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QMouseEvent>
#include <QPainter>
#include <QPushButton>
#include <QSlider>
#include <QSpinBox>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

/// One slice of the volume in gray, with y up as in the 3D view. The darkest
/// and brightest hundredth are left out of the gray range.
QImage sliceImage(vtkImageData* data, vtkDataArray* scalars, int slice)
{
  int dims[3];
  data->GetDimensions(dims);
  const vtkIdType count = vtkIdType(dims[0]) * dims[1];
  const vtkIdType start = count * slice;
  std::vector<float> values(count);
  for (vtkIdType i = 0; i < count; ++i) {
    values[i] = static_cast<float>(scalars->GetComponent(start + i, 0));
  }
  std::vector<float> sorted;
  for (vtkIdType i = 0; i < count; i += std::max<vtkIdType>(1, count / 50000)) {
    if (std::isfinite(values[i])) {
      sorted.push_back(values[i]);
    }
  }
  std::sort(sorted.begin(), sorted.end());
  const float low = sorted.empty() ? 0 : sorted[sorted.size() / 100];
  const float high =
    sorted.empty() ? 1 : sorted[sorted.size() - 1 - sorted.size() / 100];
  const float scale = high > low ? 255 / (high - low) : 0;

  QImage image(dims[0], dims[1], QImage::Format_Grayscale8);
  for (int y = 0; y < dims[1]; ++y) {
    uchar* line = image.scanLine(dims[1] - 1 - y);
    for (int x = 0; x < dims[0]; ++x) {
      const float value = (values[vtkIdType(y) * dims[0] + x] - low) * scale;
      line[x] = std::isfinite(value)
                  ? static_cast<uchar>(std::clamp(value, 0.f, 255.f))
                  : 0;
    }
  }
  return image;
}

/// Shows the image, and lets the mouse draw a rectangle on it.
class DrawView : public QWidget
{
public:
  DrawView(QWidget* parent) : QWidget(parent)
  {
    setObjectName("imageAreaView");
    setMinimumSize(300, 250);
    setCursor(Qt::CrossCursor);
  }

  void setImage(const QImage& image)
  {
    m_image = image;
    update();
  }

  /// In pixels of the image, y from the top
  void setArea(const QRect& area)
  {
    m_area = area;
    update();
  }
  QRect area() const { return m_area; }

  QSize sizeHint() const override { return QSize(900, 700); }

protected:
  void paintEvent(QPaintEvent*) override
  {
    QPainter painter(this);
    const QRectF target = imageRect();
    painter.setRenderHint(QPainter::SmoothPixmapTransform);
    painter.drawImage(target, m_image);
    if (m_area.isEmpty()) {
      return;
    }
    const double scale = target.width() / m_image.width();
    const QRectF box(target.topLeft() + QPointF(m_area.topLeft()) * scale,
                     QSizeF(m_area.size()) * scale);
    painter.fillRect(box, QColor(255, 200, 0, 50));
    painter.setPen(QPen(QColor(255, 200, 0), 2));
    painter.drawRect(box);
  }

  void mousePressEvent(QMouseEvent* event) override
  {
    if (event->button() == Qt::LeftButton) {
      m_start = pixel(event->position());
      setArea(QRect());
    }
  }

  void mouseMoveEvent(QMouseEvent* event) override
  {
    if (event->buttons() & Qt::LeftButton) {
      const QPoint end = pixel(event->position());
      if (end != m_start) {
        setArea(QRect(QPoint(std::min(m_start.x(), end.x()),
                             std::min(m_start.y(), end.y())),
                      QPoint(std::max(m_start.x(), end.x()),
                             std::max(m_start.y(), end.y()))));
      }
    }
  }

private:
  QRectF imageRect() const
  {
    const QSizeF fit =
      QSizeF(m_image.size()).scaled(QSizeF(size()), Qt::KeepAspectRatio);
    return QRectF(QPointF((width() - fit.width()) / 2,
                          (height() - fit.height()) / 2),
                  fit);
  }

  QPoint pixel(const QPointF& at) const
  {
    const QRectF target = imageRect();
    const double scale = m_image.width() / std::max(1.0, target.width());
    return QPoint(std::clamp(int((at.x() - target.x()) * scale), 0,
                             m_image.width() - 1),
                  std::clamp(int((at.y() - target.y()) * scale), 0,
                             m_image.height() - 1));
  }

  QImage m_image;
  QRect m_area;
  QPoint m_start;
};

} // namespace

namespace tomviz {

ImageAreaWidget::ImageAreaWidget(
  const QMap<QString, pipeline::PortData>& inputs, QWidget* parent)
  : CustomPythonNodeWidget(parent),
    m_input(inputs.value(QStringLiteral("volume")))
{
  m_layout = new QVBoxLayout(this);
  m_layout->setContentsMargins(0, 0, 0, 0);
}

void ImageAreaWidget::setJSONDescription(const QString& json)
{
  CustomPythonNodeWidget::setJSONDescription(json);
  m_json = json;
  if (m_form) {
    build(m_form->values());
  }
}

void ImageAreaWidget::getValues(QMap<QString, QVariant>& map)
{
  if (m_form) {
    map.insert(m_form->values());
  }
}

void ImageAreaWidget::setValues(const QMap<QString, QVariant>& map)
{
  build(map);
}

void ImageAreaWidget::build(const QMap<QString, QVariant>& values)
{
  delete m_form;
  delete m_buttons;
  m_form = new pipeline::NodePropertiesWidget(m_json, values, {}, this);
  // The description of a form is made to shrink to nothing, which it would
  // here, as there is more than the form
  for (auto* label : m_form->findChildren<QLabel*>()) {
    if (label->wordWrap() &&
        label->sizePolicy().verticalPolicy() == QSizePolicy::Ignored) {
      label->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Minimum);
    }
  }
  m_layout->addWidget(m_form);

  m_buttons = new QWidget(this);
  auto* layout = new QVBoxLayout(m_buttons);
  layout->setContentsMargins(9, 0, 9, 9);
  auto parameters = QJsonDocument::fromJson(m_json.toUtf8())
                      .object()
                      .value("parameters")
                      .toArray();
  for (const auto& value : parameters) {
    const auto parameter = value.toObject();
    const QString name = parameter.value("name").toString();
    const QString text = parameter.value("draw").toString();
    if (text.isEmpty() || !name.endsWith("_x")) {
      continue;
    }
    const QString area = name.chopped(2);
    auto* button = new QPushButton(text, m_buttons);
    button->setObjectName("draw_" + area);
    button->setEnabled(m_input.isValid());
    connect(button, &QPushButton::clicked, this,
            [this, area]() { draw(area); });
    layout->addWidget(button);
    // The button comes and goes with the numbers it fills in
    if (auto* first = m_form->findChild<QSpinBox*>(name + "#000")) {
      auto* row = first->parentWidget();
      row->setProperty("drawButton", QVariant::fromValue<QObject*>(button));
      row->installEventFilter(this);
      button->setVisible(!row->isHidden());
    }
  }
  m_layout->addWidget(m_buttons);
  m_layout->addStretch();
}

bool ImageAreaWidget::eventFilter(QObject* watched, QEvent* event)
{
  if (event->type() == QEvent::ShowToParent ||
      event->type() == QEvent::HideToParent) {
    auto* button = qobject_cast<QPushButton*>(
      watched->property("drawButton").value<QObject*>());
    if (button && m_buttons && m_buttons->isAncestorOf(button)) {
      button->setVisible(event->type() == QEvent::ShowToParent);
    }
  }
  return CustomPythonNodeWidget::eventFilter(watched, event);
}

void ImageAreaWidget::draw(const QString& area)
{
  auto volume = m_input.value<pipeline::VolumeDataPtr>();
  if (!m_form || !volume || !volume->isValid() || !volume->scalars()) {
    return;
  }
  QSpinBox* ends[2][2];
  for (int axis = 0; axis < 2; ++axis) {
    for (int end = 0; end < 2; ++end) {
      ends[axis][end] = m_form->findChild<QSpinBox*>(
        QString("%1_%2#00%3").arg(area, axis ? "y" : "x").arg(end));
      if (!ends[axis][end]) {
        return;
      }
    }
  }
  const auto dims = volume->dimensions();
  const int height = dims[1];

  QDialog dialog(this);
  dialog.setObjectName("imageAreaDialog");
  dialog.setWindowTitle(tr("Draw the Area"));
  auto* layout = new QVBoxLayout(&dialog);
  auto* hint = new QLabel(
    tr("Draw a box with the mouse. Move the slider to see that it fits all "
       "slices."),
    &dialog);
  hint->setWordWrap(true);
  layout->addWidget(hint);
  auto* view = new DrawView(&dialog);
  layout->addWidget(view, 1);

  auto* row = new QHBoxLayout;
  row->addWidget(new QLabel(tr("Slice"), &dialog));
  auto* slider = new QSlider(Qt::Horizontal, &dialog);
  slider->setObjectName("imageAreaSlice");
  slider->setRange(0, dims[2] - 1);
  slider->setValue(dims[2] / 2);
  row->addWidget(slider, 1);
  auto* number = new QLabel(&dialog);
  row->addWidget(number);
  layout->addLayout(row);
  auto show = [&volume, view, number](int slice) {
    view->setImage(sliceImage(volume->imageData(), volume->scalars(), slice));
    number->setText(QString::number(slice));
  };
  connect(slider, &QSlider::valueChanged, &dialog, show);
  show(slider->value());

  // The area as entered, 0 as the last pixel being the end of the image
  int now[2][2];
  bool entered = false;
  for (int axis = 0; axis < 2; ++axis) {
    now[axis][0] = ends[axis][0]->value();
    now[axis][1] = ends[axis][1]->value();
    entered = entered || now[axis][0] > 0 || now[axis][1] > 0;
    if (now[axis][1] <= 0 || now[axis][1] >= dims[axis]) {
      now[axis][1] = dims[axis] - 1;
    }
  }
  if (entered) {
    view->setArea(QRect(QPoint(now[0][0], height - 1 - now[1][1]),
                        QPoint(now[0][1], height - 1 - now[1][0])));
  }

  auto* box = new QDialogButtonBox(
    QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dialog);
  connect(box, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
  connect(box, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
  layout->addWidget(box);

  if (dialog.exec() != QDialog::Accepted || view->area().isEmpty()) {
    return;
  }
  const QRect drawn = view->area();
  ends[0][0]->setValue(drawn.left());
  ends[0][1]->setValue(drawn.right());
  ends[1][0]->setValue(height - 1 - drawn.bottom());
  ends[1][1]->setValue(height - 1 - drawn.top());
}

} // namespace tomviz
