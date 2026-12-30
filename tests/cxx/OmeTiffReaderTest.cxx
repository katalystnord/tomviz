/* This source file is part of the Tomviz project, https://tomviz.org/.
   It is released under the 3-Clause BSD License, see "LICENSE". */

#include <QApplication>
#include <QTemporaryDir>
#include <QTest>

#include <pqApplicationCore.h>
#include <pqObjectBuilder.h>
#include <pqPVApplicationCore.h>
#include <pqServerResource.h>

#include <vtkDataArray.h>
#include <vtkFieldData.h>
#include <vtkImageData.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkStringArray.h>
#include <vtkVolume.h>

extern "C"
{
#include <vtk_tiff.h>
}

#include <cstdint>
#include <string>
#include <vector>

#include "ActiveObjects.h"
#include "LoadDataReaction.h"
#include "pipeline/InputPort.h"
#include "pipeline/Link.h"
#include "pipeline/OutputPort.h"
#include "pipeline/Pipeline.h"
#include "pipeline/SourceNode.h"
#include "pipeline/data/LabelMapData.h"
#include "pipeline/sinks/VolumeSink.h"
#include "vtkOMETiffReader.h"

using namespace tomviz;

namespace {

/// An OME-TIFF whose page k is filled with the value k + 1.
bool writeOme(const QString& path, const std::string& pixels, int pages)
{
  TIFF* tif = TIFFOpen(path.toLocal8Bit().constData(), "w");
  if (!tif) {
    return false;
  }
  const std::string xml = "<?xml version=\"1.0\"?><OME><Image ID=\"Image:0\">" +
                          pixels + "</Image></OME>";
  bool ok = true;
  for (int page = 0; page < pages; ++page) {
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, 4);
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, 3);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 16);
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    if (page == 0) {
      TIFFSetField(tif, TIFFTAG_IMAGEDESCRIPTION, xml.c_str());
    }
    std::vector<uint16_t> row(4, static_cast<uint16_t>(page + 1));
    for (int y = 0; y < 3; ++y) {
      ok = ok && TIFFWriteScanline(tif, row.data(), y, 0) > 0;
    }
    ok = ok && TIFFWriteDirectory(tif);
  }
  TIFFClose(tif);
  return ok;
}

std::string pixels(const char* order, int sizeC, int sizeZ, int sizeT,
                   const char* inside)
{
  return "<Pixels ID=\"Pixels:0\" Type=\"uint16\" SizeX=\"4\" SizeY=\"3\" "
         "DimensionOrder=\"" +
         std::string(order) + "\" SizeC=\"" + std::to_string(sizeC) +
         "\" SizeZ=\"" + std::to_string(sizeZ) + "\" SizeT=\"" +
         std::to_string(sizeT) +
         "\" PhysicalSizeX=\"0.5\" PhysicalSizeY=\"0.25\" "
         "PhysicalSizeZ=\"2\" PhysicalSizeZUnit=\"nm\">" +
         inside + "</Pixels>";
}

const char* kTwoColors = "<Channel ID=\"Channel:0:0\" Name=\"Nuclei\" "
                         "EmissionWavelength=\"461\" "
                         "Color=\"65535\"/><Channel ID=\"Channel:0:1\" "
                         "EmissionWavelength=\"525.5\"/>";

/// Give a volume its data directly, without running a pipeline
bool show(pipeline::VolumeSink* volume, const pipeline::PortData& data)
{
  struct Open : pipeline::VolumeSink
  {
    using pipeline::VolumeSink::consume;
    using pipeline::VolumeSink::prepareConsume;
  };
  (volume->*&Open::prepareConsume)({ { "volume", data } });
  return (volume->*&Open::consume)({ { "volume", data } });
}

/// The value each slice of an array is filled with
QList<int> slices(vtkImageData* image, const char* name)
{
  QList<int> values;
  auto* array = image->GetPointData()->GetArray(name);
  for (int z = 0; array && z < image->GetDimensions()[2]; ++z) {
    values << static_cast<int>(array->GetTuple1(z * 12 + 5));
  }
  return values;
}

} // namespace

class OmeTiffReaderTest : public QObject
{
  Q_OBJECT

public:
  explicit OmeTiffReaderTest(pipeline::Pipeline* pipeline) : m_pip(pipeline) {}

private slots:
  void colorsArriveSeparately_data()
  {
    QTest::addColumn<QString>("order");
    QTest::addColumn<int>("times");
    QTest::addColumn<QString>("blocks");
    QTest::addColumn<QList<int>>("first");
    QTest::addColumn<QList<int>>("second");
    using L = QList<int>;
    QTest::newRow("colors first")
      << "XYCZT" << 1 << "" << L{ 1, 3, 5 } << L{ 2, 4, 6 };
    QTest::newRow("slices first")
      << "XYZCT" << 1 << "<TiffData/>" << L{ 1, 2, 3 } << L{ 4, 5, 6 };
    QTest::newRow("two times")
      << "XYTCZ" << 2 << "" << L{ 1, 5, 9 } << L{ 3, 7, 11 };
    QTest::newRow("pages in their own order")
      << "XYCZT" << 1
      << "<TiffData IFD=\"0\" FirstC=\"1\" PlaneCount=\"1\"/>"
         "<TiffData IFD=\"1\" FirstC=\"1\" FirstZ=\"1\"/>"
         "<TiffData IFD=\"2\" FirstC=\"1\" FirstZ=\"2\"/>"
         "<TiffData IFD=\"3\"/><TiffData IFD=\"4\" FirstZ=\"1\"/>"
         "<TiffData IFD=\"5\" FirstZ=\"2\"/>"
      << L{ 4, 5, 6 } << L{ 1, 2, 3 };
  }

  void colorsArriveSeparately()
  {
    QFETCH(QString, order);
    QFETCH(int, times);
    QFETCH(QString, blocks);
    QFETCH(QList<int>, first);
    QFETCH(QList<int>, second);
    const QString path = m_dir.filePath("colors.ome.tif");
    const std::string inside = kTwoColors + blocks.toStdString();
    QVERIFY(writeOme(
      path, pixels(order.toLatin1().constData(), 2, 3, times, inside.c_str()),
      6 * times));

    vtkNew<vtkOMETiffReader> reader;
    reader->SetFileName(path.toLocal8Bit().constData());
    reader->Update();
    auto* image = reader->GetOutput();
    QCOMPARE(image->GetPointData()->GetNumberOfArrays(), 2 * times);
    QCOMPARE(slices(image, "Nuclei"), first);
    QCOMPARE(slices(image, "Channel 2"), second);

    // The voxel size and its unit
    QCOMPARE(image->GetSpacing()[0], 0.5);
    QCOMPARE(image->GetSpacing()[1], 0.25);
    QCOMPARE(image->GetSpacing()[2], 2.0);
    auto* units = vtkStringArray::SafeDownCast(
      image->GetFieldData()->GetAbstractArray("units"));
    QCOMPARE(units->GetValue(2), std::string("nm"));

    // What is known of the light, for each color
    double wave[2];
    auto* emission = image->GetFieldData()->GetArray("lens_emission");
    QVERIFY(emission && emission->GetNumberOfTuples() == 2);
    emission->GetTuple(0, &wave[0]);
    emission->GetTuple(1, &wave[1]);
    QCOMPARE(wave[0], 461.0);
    QCOMPARE(wave[1], 525.5);
    QVERIFY(!image->GetFieldData()->HasArray("lens_excitation"));

    // 65535 is blue (0x0000ffff, RGBA)
    double color[3];
    image->GetFieldData()->GetArray("channel_colors")->GetTuple(0, color);
    QCOMPARE(color[0], 0.0);
    QCOMPARE(color[2], 255.0);
  }

  // Elements with a prefix, as some programs write them, and a scan that was
  // stopped after two of its three time points
  void timePointsBecomeSteps()
  {
    const QString path = m_dir.filePath("times.tif");
    std::string inside = "<Channel ID=\"Channel:0:0\" Name=\"Nuclei\"/>"
                         "<Channel ID=\"Channel:0:1\" Name=\"Cells\"/>";
    for (int t = 0; t < 3; ++t) {
      inside += "<Plane TheC=\"0\" TheZ=\"0\" TheT=\"" + std::to_string(t) +
                "\" DeltaT=\"" + std::to_string(500 + 1500 * t) +
                "\" DeltaTUnit=\"ms\"/>";
    }
    QString xml =
      QString::fromStdString(pixels("XYCZT", 2, 3, 3, inside.c_str()));
    xml.replace("<", "<OME:").replace("<OME:/", "</OME:");
    QVERIFY(writeOme(path, xml.toStdString(), 12));
    QVERIFY(vtkOMETiffReader::IsOme(path.toLocal8Bit().constData()));

    vtkNew<vtkOMETiffReader> reader;
    reader->SetFileName(path.toLocal8Bit().constData());
    reader->Update();
    auto volume = pipeline::VolumeData::fromReader(reader->GetOutput());
    const auto steps = volume->timeSteps();
    QCOMPARE(steps.size(), 2);
    QCOMPARE(steps[1].label, QString("Time 2 of 2: 1.5 s"));
    QCOMPARE(slices(steps[0].image, "Cells"), (QList<int>{ 2, 4, 6 }));
    QCOMPARE(slices(steps[1].image, "Nuclei"), (QList<int>{ 7, 9, 11 }));
    QCOMPARE(slices(steps[1].image, "Cells"), (QList<int>{ 8, 10, 12 }));
    QVERIFY(steps[1].image->GetFieldData()->HasArray("channel_colors"));
    QCOMPARE(volume->imageData(), steps[0].image.Get());

    // All of them in one image, for operators, and back
    auto all = volume->allTimePoints();
    QCOMPARE(all->GetPointData()->GetNumberOfArrays(), 4);
    QCOMPARE(slices(all, "Cells @2"), (QList<int>{ 8, 10, 12 }));
    const auto again = pipeline::VolumeData::fromReader(all)->timeSteps();
    QCOMPARE(again[1].label, steps[1].label);
    QCOMPARE(slices(again[1].image, "Cells"), (QList<int>{ 8, 10, 12 }));
    QCOMPARE(slices(steps[1].image, "Cells"), (QList<int>{ 8, 10, 12 }));
  }

  void oneColorIsAsBefore()
  {
    const QString path = m_dir.filePath("one.ome.tif");
    QVERIFY(writeOme(path, pixels("XYCZT", 1, 3, 1, ""), 3));
    vtkNew<vtkOMETiffReader> reader;
    reader->SetFileName(path.toLocal8Bit().constData());
    reader->Update();
    QCOMPARE(reader->GetOutput()->GetPointData()->GetNumberOfArrays(), 1);
    QCOMPARE(slices(reader->GetOutput(), "Tiff Scalars"),
             (QList<int>{ 1, 2, 3 }));
    QVERIFY(
      !reader->GetOutput()->GetFieldData()->GetAbstractArray("channel_names"));
  }

  void eachColorHasItsVolume()
  {
    const QString path = m_dir.filePath("open.ome.tif");
    QVERIFY(writeOme(path, pixels("XYCZT", 2, 3, 1, kTwoColors), 6));
    ActiveObjects::instance().setPipeline(m_pip);
    QJsonObject options;
    options["addToRecent"] = false;
    options["createCameraOrbit"] = false;
    QVERIFY(LoadDataReaction::loadData(path, options));
    QList<pipeline::VolumeSink*> volumes;
    for (auto* node : m_pip->nodes()) {
      if (auto* volume = qobject_cast<pipeline::VolumeSink*>(node)) {
        volumes << volume;
      }
    }
    QCOMPARE(volumes.size(), 2);
    QCOMPARE(volumes[0]->label(), QString("Nuclei"));
    for (int i = 0; i < 2; ++i) {
      QCOMPARE(volumes[i]->activeScalars(), i);
      QVERIFY(volumes[i]->useDetachedColorMap());
    }
    QVERIFY(volumes[0]->colorMap() != volumes[1]->colorMap());

    // Labels are not drawn with the map and lighting of a color, which are
    // kept for the scan
    auto* own = volumes[0]->colorMap();
    auto* input = volumes[0]->inputPort("volume");
    auto* scan = input->link()->from();
    auto* labels = new pipeline::SourceNode();
    labels->addOutput("labels", pipeline::PortType::LabelMap);
    m_pip->addNode(labels);
    m_pip->removeLink(input->link());
    m_pip->createLink(labels->outputPort("labels"), input);
    QVERIFY(volumes[0]->colorMap() != own);
    m_pip->removeLink(input->link());
    m_pip->createLink(scan, input);
    QCOMPARE(volumes[0]->colorMap(), own);

    const auto data = scan->data();
    vtkNew<vtkImageData> image;
    image->SetDimensions(2, 2, 2);
    image->AllocateScalars(VTK_UNSIGNED_CHAR, 1);
    image->GetPointData()->GetScalars()->Fill(1);
    const pipeline::PortData map(
      pipeline::makeVolumeData(image.Get(), pipeline::PortType::LabelMap),
      pipeline::PortType::LabelMap);
    QVERIFY(show(volumes[0], data) && show(volumes[1], data));
    QVERIFY(!volumes[0]->lighting());
    QVERIFY(show(volumes[0], map));
    QVERIFY(volumes[0]->lighting());
    QVERIFY(show(volumes[0], data));
    QVERIFY(!volumes[0]->lighting());

    // One result of both colors is drawn once and not in the map of a color
    vtkNew<vtkImageData> one;
    one->SetDimensions(2, 2, 2);
    one->AllocateScalars(VTK_FLOAT, 1);
    one->GetPointData()->GetScalars()->SetName("Efficiency");
    one->GetPointData()->GetScalars()->Fill(1);
    const pipeline::PortData result(
      pipeline::makeVolumeData(one.Get(), pipeline::PortType::ImageData),
      pipeline::PortType::ImageData);
    auto drawn = [&volumes](int i) {
      return volumes[i]->volumeProp()->GetVisibility() != 0;
    };
    QVERIFY(show(volumes[0], result) && show(volumes[1], result));
    QVERIFY(drawn(0) != drawn(1));
    QCOMPARE(volumes[1]->serialize()["activeScalars"].toString(),
             volumes[1]->label());
    QVERIFY(volumes[0]->colorMap() != own);
    const int first = drawn(0) ? 0 : 1;
    volumes[first]->setVisibility(false);
    QVERIFY(!drawn(first) && drawn(1 - first));
    volumes[first]->setVisibility(true);
    QVERIFY(drawn(first) && !drawn(1 - first));
    QVERIFY(show(volumes[0], data) && show(volumes[1], data));
    QVERIFY(drawn(0) && drawn(1));
    QCOMPARE(volumes[0]->colorMap(), own);
    QCOMPARE(volumes[1]->renderedArrayName(), volumes[1]->label());
  }

private:
  QTemporaryDir m_dir;
  pipeline::Pipeline* m_pip;
};

int main(int argc, char** argv)
{
  qputenv("QT_QPA_PLATFORM", "offscreen");
  QApplication app(argc, argv);
  pqPVApplicationCore appCore(argc, argv);
  pqApplicationCore::instance()->getObjectBuilder()->createServer(
    pqServerResource("builtin:"));
  pipeline::Pipeline pipeline;
  OmeTiffReaderTest tc(&pipeline);
  return QTest::qExec(&tc, argc, argv);
}

#include "OmeTiffReaderTest.moc"
