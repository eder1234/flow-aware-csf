"""Synthetic-only fixtures. No participant files or identifiers are used."""
import numpy as np
import pytest
import torch
from pydicom.dataset import FileDataset, FileMetaDataset, Dataset
from pydicom.uid import generate_uid, MRImageStorage, EnhancedMRImageStorage, ExplicitVRLittleEndian


@pytest.fixture(autouse=True)
def small_cpu_thread_pool():
    old = torch.get_num_threads(); torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def dicom_object(path, series, study, reference, component, time, values, enhanced=False):
    meta = FileMetaDataset(); meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = EnhancedMRImageStorage if enhanced else MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    d = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0"*128)
    d.SOPClassUID = meta.MediaStorageSOPClassUID; d.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    d.SeriesInstanceUID = series; d.StudyInstanceUID = study; d.FrameOfReferenceUID = reference
    d.Modality = "MR"; d.PatientName = "Synthetic^Only"; d.PatientID = "SYNTHETIC"
    d.Rows = values.shape[-2]; d.Columns = values.shape[-1]
    d.SamplesPerPixel = 1; d.PhotometricInterpretation = "MONOCHROME2"
    d.BitsAllocated = 16; d.BitsStored = 16; d.HighBit = 15; d.PixelRepresentation = 0
    d.ImageType = ["ORIGINAL", "PRIMARY", component]
    d.PixelSpacing = [.5, .5]; d.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]; d.ImagePositionPatient = [0, 0, 0]
    d.RescaleSlope = 1; d.RescaleIntercept = 0
    if enhanced:
        d.NumberOfFrames = len(values)
        shared = Dataset(); orient = Dataset(); orient.ImageOrientationPatient = d.ImageOrientationPatient
        position = Dataset(); position.ImagePositionPatient = d.ImagePositionPatient
        spacing = Dataset(); spacing.PixelSpacing = d.PixelSpacing
        shared.PlaneOrientationSequence = [orient]; shared.PlanePositionSequence = [position]; shared.PixelMeasuresSequence = [spacing]
        d.SharedFunctionalGroupsSequence = [shared]
        frames = []
        for i in range(len(values)):
            f = Dataset(); content = Dataset(); content.TemporalPositionIndex = i+1
            cardiac = Dataset(); cardiac.NominalCardiacTriggerDelayTime = i*250.
            kind = Dataset(); kind.ComplexImageComponent = "PHASE" if component == "P" else "MAGNITUDE"
            f.FrameContentSequence = [content]; f.CardiacSynchronizationSequence = [cardiac]; f.MRImageFrameTypeSequence = [kind]
            frames.append(f)
        d.PerFrameFunctionalGroupsSequence = frames
    else:
        d.TriggerTime = time; d.TemporalPositionIdentifier = int(time/250)+1
    d.PixelData = values.astype("<u2").tobytes()
    d.save_as(path, enforce_file_format=True)
    return d


@pytest.fixture
def synthetic_dicoms(tmp_path):
    study, reference, mag, phase = [generate_uid() for _ in range(4)]
    for i in range(4):
        # Opposite filename order must not change temporal pairing.
        dicom_object(tmp_path/f"m_{3-i}.dcm", mag, study, reference, "M", i*250, np.full((96, 96), 1000+i*100))
        dicom_object(tmp_path/f"p_{i}.dcm", phase, study, reference, "P", i*250, np.full((96, 96), 1000+i*100))
    return tmp_path, mag, phase

