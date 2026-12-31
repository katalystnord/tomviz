/* This source file is part of the Tomviz project, https://tomviz.org/.
   It is released under the 3-Clause BSD License, see "LICENSE". */

#include <gtest/gtest.h>

#include "ImageAreaWidget.h"
#include "pipeline/PortData.h"
#include "pipeline/PortType.h"
#include "pipeline/data/VolumeData.h"

#include <vtkImageData.h>
#include <vtkNew.h>

#include <QApplication>
#include <QCheckBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QLayout>
#include <QMouseEvent>
#include <QPushButton>
#include <QSpinBox>
#include <QTest>
#include <QTimer>

#include "TomvizTest.h"

using namespace tomviz;
using namespace tomviz::pipeline;

TEST(ImageAreaWidgetTest, DrawnBoxIsEntered)
{
  tomviz_test::ensureQApp();
  vtkNew<vtkImageData> image;
  image->SetDimensions(100, 50, 3);
  image->AllocateScalars(VTK_UNSIGNED_CHAR, 1);
  for (int i = 0; i < 100 * 50 * 3; ++i) {
    static_cast<unsigned char*>(image->GetScalarPointer())[i] = i % 100;
  }
  auto volume = std::make_shared<VolumeData>(image);
  QMap<QString, PortData> inputs;
  inputs["volume"] = PortData(std::any(VolumeDataPtr(volume)),
                              PortType::ImageData);

  ImageAreaWidget widget(inputs);
  widget.setJSONDescription(R"({"parameters": [
    {"name": "area_x", "type": "int", "default": [0, 0], "draw": "Draw"},
    {"name": "area_y", "type": "int", "default": [0, 0]}]})");
  widget.setValues({});
  auto* button = widget.findChild<QPushButton*>("draw_area");
  ASSERT_TRUE(button);

  // A box from a quarter to half of the width, over the top half
  QTimer::singleShot(0, [&widget]() {
    auto* dialog = widget.findChild<QDialog*>("imageAreaDialog");
    ASSERT_TRUE(dialog);
    auto* view = dialog->findChild<QWidget*>("imageAreaView");
    // Twice as wide as high, as the image, so that it fills the view
    view->setFixedSize(800, 400);
    dialog->layout()->activate();
    QTest::mousePress(view, Qt::LeftButton, {}, QPoint(204, 4));
    QMouseEvent move(QEvent::MouseMove, QPointF(404, 196), QPointF(404, 196),
                     Qt::NoButton, Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(view, &move);
    dialog->findChild<QDialogButtonBox*>()
      ->button(QDialogButtonBox::Ok)
      ->click();
  });
  button->click();

  // The button of an area that is hidden is hidden too
  widget.setJSONDescription(R"({"parameters": [
    {"name": "on", "type": "bool", "default": false},
    {"name": "area_x", "type": "int", "default": [0, 0], "draw": "Draw",
     "visible_if": "on == true"},
    {"name": "area_y", "type": "int", "default": [0, 0]}]})");
  button = widget.findChild<QPushButton*>("draw_area");
  EXPECT_TRUE(button->isHidden());
  widget.findChild<QCheckBox*>("on")->setChecked(true);
  EXPECT_FALSE(button->isHidden());

  QMap<QString, QVariant> values;
  widget.getValues(values);
  auto x = values["area_x"].toList();
  auto y = values["area_y"].toList();
  ASSERT_EQ(x.size(), 2);
  EXPECT_EQ(x[0].toInt(), 25);
  EXPECT_EQ(x[1].toInt(), 50);
  // y is up in the volume, down on the screen
  EXPECT_EQ(y[0].toInt(), 25);
  EXPECT_EQ(y[1].toInt(), 49);
}
