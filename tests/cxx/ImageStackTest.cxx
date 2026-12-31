/* This source file is part of the Tomviz project, https://tomviz.org/.
   It is released under the 3-Clause BSD License, see "LICENSE". */

#include <QTemporaryDir>
#include <QTest>

#include <vtkImageData.h>
#include <vtkNew.h>
#include <vtkPNGWriter.h>

#include "FileReader.h"
#include "ImageStackDialog.h"
#include "ImageStackModel.h"

using namespace tomviz;

namespace {

/// Image i of a stack, with 100 * i + x + 4 * y at x and y
QString writeSlice(const QTemporaryDir& dir, int i, int components)
{
  vtkNew<vtkImageData> image;
  image->SetDimensions(4, 3, 1);
  image->AllocateScalars(components == 1 ? VTK_UNSIGNED_SHORT
                                         : VTK_UNSIGNED_CHAR,
                         components);
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 4; ++x) {
      for (int c = 0; c < components; ++c) {
        image->SetScalarComponentFromDouble(x, y, 0, c, 100 * i + x + 4 * y);
      }
    }
  }
  const auto name = dir.filePath(QString("slice %1.png").arg(i));
  vtkNew<vtkPNGWriter> writer;
  writer->SetFileName(name.toStdString().c_str());
  writer->SetInputData(image);
  writer->Write();
  return name;
}

} // namespace

class ImageStackTest : public QObject
{
  Q_OBJECT

private slots:
  void pngStack_data()
  {
    QTest::addColumn<int>("components");
    QTest::newRow("gray, 16 bits") << 1;
    QTest::newRow("gray saved in color") << 3;
    QTest::newRow("with opacity") << 4;
  }

  void pngStack()
  {
    QFETCH(int, components);
    QTemporaryDir dir;
    QStringList names;
    for (int i = 0; i < 3; ++i) {
      names << writeSlice(dir, i, components);
    }
    QJsonObject options;
    options["spacing"] = QJsonArray{ 10.0, 0.0, 20.0 };
    auto image = readImageData(names, options).imageData;
    QVERIFY(image);
    QCOMPARE(image->GetDimensions()[2], 3);
    QCOMPARE(image->GetNumberOfScalarComponents(), 1);
    QCOMPARE(image->GetScalarComponentAsDouble(1, 2, 2, 0), 209.0);
    QCOMPARE(image->GetSpacing()[0], 10.0);
    QCOMPARE(image->GetSpacing()[1], 1.0);
    QCOMPARE(image->GetSpacing()[2], 20.0);
  }

  void folder()
  {
    QTemporaryDir dir;
    // By number and not by name
    for (int i : { 10, 9, 1 }) {
      writeSlice(dir, i, 1);
    }
    QFile other(dir.filePath("notes 2.txt"));
    QVERIFY(other.open(QIODevice::WriteOnly));
    ImageStackDialog dialog;
    dialog.processDirectory(dir.path());
    const auto stack = dialog.getStackSummary();
    QCOMPARE(stack.size(), 3);
    QCOMPARE(stack[0].pos, 1);
    QCOMPARE(stack[2].pos, 10);
    QVERIFY(stack[0].selected);
    QCOMPARE(stack[0].m, 4);
    QCOMPARE(stack[0].n, 3);
    QCOMPARE(dialog.getSpacing(), (QJsonArray{ 0.0, 0.0, 0.0 }));
  }

  void oneImage()
  {
    QTemporaryDir dir;
    ImageStackDialog dialog;
    dialog.processFiles({ writeSlice(dir, 1, 1) });
    QCOMPARE(dialog.getStackSummary().size(), 1);
    QVERIFY(dialog.getStackSummary()[0].consistent);
  }
};

QTEST_MAIN(ImageStackTest)
#include "ImageStackTest.moc"
