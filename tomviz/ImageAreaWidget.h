/* This source file is part of the Tomviz project, https://tomviz.org/.
   It is released under the 3-Clause BSD License, see "LICENSE". */

#ifndef tomvizImageAreaWidget_h
#define tomvizImageAreaWidget_h

#include "CustomPythonNodeWidget.h"
#include "PortData.h"

#include <QMap>
#include <QPointer>

class QPushButton;
class QVBoxLayout;

namespace tomviz {

namespace pipeline {
class NodePropertiesWidget;
}

/// The parameters of an operator that works on an area of the slices, with a
/// button to draw each area on the image. An area is two parameters of two
/// whole numbers each, first and last pixel, named "<area>_x" and "<area>_y";
/// 0, 0 is the whole length. "draw" of the first one is the button's text.
class ImageAreaWidget : public pipeline::CustomPythonNodeWidget
{
  Q_OBJECT

public:
  ImageAreaWidget(const QMap<QString, pipeline::PortData>& inputs,
                  QWidget* parent = nullptr);

  void getValues(QMap<QString, QVariant>& map) override;
  void setValues(const QMap<QString, QVariant>& map) override;
  void setJSONDescription(const QString& json) override;

protected:
  bool eventFilter(QObject* watched, QEvent* event) override;

private:
  void build(const QMap<QString, QVariant>& values);
  void draw(const QString& area);

  pipeline::PortData m_input;
  QString m_json;
  QVBoxLayout* m_layout = nullptr;
  QPointer<pipeline::NodePropertiesWidget> m_form;
  QPointer<QWidget> m_buttons;
};

} // namespace tomviz

#endif
