import torch
import torch.nn as nn
import torchvision
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import pathlib
import struct
from torchinfo import summary
import os
import datetime
from pathlib import Path
from common import SchedulerParams
from common import Common
from CelebADataset import CelebADataset
import pandas as pd
import shutil
from torch.nn.utils import spectral_norm

device = torch.device("cuda:0")

# Root directory for dataset
dataroot = "data/celeba"

channels = 3

disFeatures = 32
genFeatures = 32

latentSize = 124

imageSize = 128

batch_size = 128

inOutModules = 5

baseTrainingPath = Path("/home/rrasulov")
#baseTrainingPath = Path("E:/NNTrainDirection")

attributeFilters = ['Male', 'Big_Lips', 'Chubby', 'Attractive', 'Young']
attributesSize = len(attributeFilters)
attributeLabelsPath = baseTrainingPath / Path("training_data/list_attr_celeba.txt")

alignDataSetPath = baseTrainingPath / Path("training_data/align_dataset/img_align_celeba")
unalignDataSetPath = baseTrainingPath / Path("training_data/unalign_dataset/img_celeba")
#modelsPath = pathlib.Path(__file__).parent.resolve()
runDataPath = baseTrainingPath / Path("run_data")
modelsPath = "models"
intermediatePath = "intermediete_images"
modelLoadPath = baseTrainingPath / Path("run_data/20250916-191438_SupervisedGan/models")

class DiscriminatorModule(nn.Module):
	def __init__(self, inFeaturesCount, outFeaturesCount, gn = 8):
		super(DiscriminatorModule, self).__init__()
		self.inFeaturesCount = inFeaturesCount
		self.outFeaturesCount = outFeaturesCount

		self.main = nn.Sequential(
			nn.AvgPool2d(kernel_size=2, stride=2),
			spectral_norm(nn.Conv2d(inFeaturesCount, outFeaturesCount, kernel_size=3, stride=1, padding=1, bias=False)),
			nn.GroupNorm(gn, outFeaturesCount),
			nn.LeakyReLU(0.2, inplace=True),
		)

		self.fromRGB = nn.Sequential(
			spectral_norm(nn.Conv2d(channels, inFeaturesCount, kernel_size=1, stride=1, padding=0, bias=False)),
			nn.GroupNorm(gn, inFeaturesCount),
			nn.LeakyReLU(0.2, inplace=True),
		)

	def forward(self, features, image):
		rgbFeatures = self.fromRGB(image)
		return self.main(features + rgbFeatures)

class GeneratorModule(nn.Module):
	def __init__(self, inFeaturesCount, outFeaturesCount):
		super(GeneratorModule, self).__init__()

		self.main = nn.Sequential(
			nn.Upsample(scale_factor=2, mode='bilinear'),
			nn.Conv2d(inFeaturesCount, outFeaturesCount, kernel_size=3, stride=1, padding=1, bias=False),
			nn.BatchNorm2d(outFeaturesCount),
			nn.ReLU(inplace=True),
		)

		self.toRGB = nn.Sequential(
			nn.Conv2d(outFeaturesCount, channels, kernel_size=3, stride=1, padding=1, bias=False),
			nn.Tanh()
		)

	def forward(self, input):
		features = self.main(input)
		rgb = self.toRGB(features)
		return features, rgb

class Discriminator(nn.Module):
	def __init__(self):
		super(Discriminator, self).__init__()

		featuresCounts = [
			disFeatures,
			disFeatures * 2,
			disFeatures * 4,
			disFeatures * 4,
			disFeatures * 8,
			disFeatures * 16]

		self.disModules = nn.ModuleList()
		for i in range(inOutModules):
			module = DiscriminatorModule(featuresCounts[i], featuresCounts[i + 1])
			self.disModules.append(module)

		self.likelihoodFinal = nn.Sequential(
			nn.Flatten(),
			nn.Linear(featuresCounts[-1] * 4 * 4, 1, bias=True),
		)

		self.attributesFinal = nn.Sequential(
			nn.Flatten(),
			nn.Linear(featuresCounts[-1] * 4 * 4, attributesSize, bias=True),
		)

	def forward(self, images):
		B = images.size(0)

		rescaledImageSize = imageSize
		inFeatures = torch.zeros(B, self.disModules[0].inFeaturesCount, rescaledImageSize, rescaledImageSize, device=device)
		for module in self.disModules:
			imagesScaled = nn.functional.interpolate(images, (rescaledImageSize, rescaledImageSize), mode='bilinear')
			inFeatures = module(inFeatures, imagesScaled)
			rescaledImageSize = int(rescaledImageSize / 2)

		# inFeatures is a 4x4 matrix of features
		likelihood = self.likelihoodFinal(inFeatures)
		attributes = self.attributesFinal(inFeatures)
		return likelihood, attributes

class Generator(nn.Module):
	def __init__(self):
		super(Generator, self).__init__()

		### todo: attributes mapping using MLP

		self.project = nn.Sequential(
			nn.Linear(latentSize + attributesSize, genFeatures * 16 * 4 * 4, bias=False),
			nn.LazyBatchNorm1d(),
		)

		featuresCounts = [
			genFeatures * 16,
			genFeatures * 8,
			genFeatures * 4,
			genFeatures * 2,
			genFeatures * 2,
			genFeatures]

		self.genModules = nn.ModuleList()
		for i in range(inOutModules):
			module = GeneratorModule(featuresCounts[i], featuresCounts[i + 1])
			self.genModules.append(module)

	def forward(self, noise, attributes):
		B = noise.size(0)
		input = torch.cat((noise, attributes), 1)
		inFeatures = self.project(input).view(B, genFeatures * 16, 4, 4)

		completeRGB = torch.zeros(B, channels, imageSize, imageSize, device=device)
		for module in self.genModules:
			inFeatures, rgb = module(inFeatures)
			rgb = nn.functional.interpolate(rgb, (imageSize, imageSize), mode='bilinear')
			completeRGB += rgb
		return completeRGB

def learn(discriminator, generator, dLosses, gLosses):
	# discriminator.load_state_dict(torch.load(modelLoadPath / 'discriminator.pth', weights_only=True), strict=False)
	# generator.load_state_dict(torch.load(modelLoadPath / 'generator.pth', weights_only=True), strict=False)
	# print(f'loaded from {modelLoadPath}')

	# Male Big_Lips Chubby Attractive Young
	attributeLabels = pd.read_csv(attributeLabelsPath, sep=r'\s+', header=1)
	attributeLabels = attributeLabels[attributeFilters]

	runData = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
	currentRunPath = runDataPath / (runData + '_SupervisedGan')
	currentModelsPath = currentRunPath / modelsPath 
	intermediateDataPath = currentRunPath / intermediatePath
	currentModelsPath.mkdir(parents=True, exist_ok=True)
	intermediateDataPath.mkdir(parents=True, exist_ok=True)

	current_file_path = Path(__file__).absolute()
	shutil.copy(current_file_path, currentModelsPath)
	print(f'code {current_file_path} saved by {currentModelsPath}')

	transform=transforms.Compose([
		transforms.Resize(imageSize),
		transforms.CenterCrop(imageSize),
		transforms.ToTensor(),
		transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
	dataset = CelebADataset(unalignDataSetPath, attributeLabels, transform=transform)

	dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
											 shuffle=True, num_workers=2, pin_memory=True)

	likelihoodCriterion = nn.BCEWithLogitsLoss()
	attributesCriterion = nn.BCEWithLogitsLoss()

	attributeFactor = 1.

	lr = 0.0002 #😫
	beta1 = 0.5 #momentumCoef
	beta2 = 0.999 #decayRate
	### m = beta1*m + (1-beta1)*dx
	### cache = beta2*cache + (1-beta2)*(dx**2)
	### x += - learning_rate * m / (np.sqrt(cache) + eps)
	discriminatorOpt = torch.optim.Adam(discriminator.parameters(), lr=lr * 0.5, betas=(beta1, beta2))
	generatorOpt = torch.optim.Adam(generator.parameters(), lr=lr, betas=(beta1, beta2))

	for epoch in range(300):
		for i, data in enumerate(dataloader):
			images = data[0].to(device)
			attributes = data[1].to(device)
			attributes01 = (attributes + 1) / 2
			b_size = images.size(0)

			realLabels = torch.full((b_size,1), 1, dtype=torch.float32, device=device, requires_grad=False)
			fakeLabels = torch.full((b_size,1), 0, dtype=torch.float32, device=device, requires_grad=False)
			noise = torch.randn(b_size, latentSize, device=device, requires_grad=False)
			generated = generator(noise, attributes)

			# Discriminator likelihood error
			discriminator.zero_grad()
			realDiscriminatorScore, predictedRealAttributes = discriminator(images)
			realDiscriminatorError = likelihoodCriterion(realDiscriminatorScore, realLabels)
			generatedDiscriminatorScore, _ = discriminator(generated.detach())
			generatedDiscriminatorScoreError = likelihoodCriterion(generatedDiscriminatorScore, fakeLabels)
			# todo: learn to falsify generator attributes

			discriminatorLikelihoodError = (realDiscriminatorError + generatedDiscriminatorScoreError) / 2
			discriminatorLikelihoodError.backward(retain_graph=True)

			# Discriminator attributes error
			discriminatorAttributesError = attributeFactor * attributesCriterion(predictedRealAttributes, attributes01)
			discriminatorAttributesError.backward(retain_graph=True)

			discriminatorOpt.step()


			## Generator likelihood optimization
			generator.zero_grad()
			generatedDiscriminatorScore2, predictedFakeAttributes = discriminator(generated)
			generatedDiscriminatorScore2Error = likelihoodCriterion(generatedDiscriminatorScore2, realLabels)
			
			generatorError = generatedDiscriminatorScore2Error
			generatorError.backward(retain_graph=True)

			# Generator attributes error
			generatorAttributesError = attributeFactor * attributesCriterion(predictedFakeAttributes, attributes01)
			generatorAttributesError.backward(retain_graph=True)

			generatorOpt.step()


			dLosses.append((discriminatorLikelihoodError).item())
			gLosses.append((generatorError).item())

			if i % 100 == 99:
				print(f'[epoch - {epoch}, {i}/{len(dataloader)}]')
				print(f'discriminator real (m/e): {torch.nn.functional.sigmoid(realDiscriminatorScore).mean():.6f} / {realDiscriminatorError:.6f}')
				print(f'discriminator generated (m/e): {torch.nn.functional.sigmoid(generatedDiscriminatorScore).mean():.6f} / {generatedDiscriminatorScoreError:.6f}')
				print(f'discriminator generated 2 (m/e): {torch.nn.functional.sigmoid(generatedDiscriminatorScore2).mean():.6f} / {generatedDiscriminatorScore2Error:.6f}')
				print(f'discriminatorAttributesError: {discriminatorAttributesError:.6f}')
				print(f'generatorAttributesError: {generatorAttributesError:.6f}')

				with torch.no_grad():
					def saveImages(type, images):
						imagesUnnorm = images.detach().cpu() / 2 + 0.5
						imagesPath = intermediateDataPath / f'{epoch}_{i}_{type}.png'
						imageCollection = torchvision.utils.make_grid(imagesUnnorm, 4)
						torchvision.utils.save_image(imageCollection, imagesPath)
						print(f'intermediate images are stored as \'{imagesPath}\'')

					latent = torch.randn(8, latentSize, device=device)

					#attributeFilters = ['Male', 'Big_Lips', 'Chubby', 'Attractive', 'Young']
					femaleAttributes = torch.tensor([0., 1., 1., 1., 1.], device=device).repeat(8, 1)
					attractiveRandomImages = generator(latent, femaleAttributes)
					saveImages('femalerand', attractiveRandomImages)

					maleAttributes = torch.tensor([1., 0., 0., 0., 0.], device=device).repeat(8, 1)
					unattractiveRandomImages = generator(latent, maleAttributes)
					saveImages('malerand', unattractiveRandomImages)

		if epoch % 5 == 0:
			Common.save_integer_list(dLosses, currentModelsPath / "dLosses.list")
			Common.save_integer_list(gLosses, currentModelsPath / "gLosses.list")
			print(f'losses safed to {currentModelsPath}')
			torch.save(discriminator.state_dict(), currentModelsPath / 'discriminator.pth')
			torch.save(generator.state_dict(), currentModelsPath / 'generator.pth')
			print(f'models safed to {currentModelsPath}')

if __name__ == '__main__':
	runDataPath.mkdir(parents=True, exist_ok=True)

	discriminator = Discriminator()
	discriminator.to(device)
	discriminator.apply(Common.weights_init)

	generator = Generator()
	generator.to(device)
	generator.apply(Common.weights_init)
	
	gLosses = []
	dLosses = []

	train = 4

	if train == 0:
		learn(discriminator, generator, dLosses, gLosses)
	elif train == 1:
		summary(discriminator, input_size=(batch_size, 3, imageSize, imageSize), device=device)
		summary(generator, input_size=[(batch_size, latentSize), (batch_size, attributesSize)], device=device)
	elif train == 2:
		Common.legend(Path("/home/rrasulov/nntest"), modelLoadPath, dLosses, gLosses)
	else:
		discriminator.load_state_dict(torch.load(modelLoadPath / 'discriminator.pth', weights_only=True))
		generator.load_state_dict(torch.load(modelLoadPath / 'generator.pth', weights_only=True))
		latent = torch.randn(8, latentSize, device=device)

		femaleAttributes = torch.tensor([0., 1., 1., 1., 1.], device=device).repeat(8, 1)
		attractiveRandomImages = generator(latent, femaleAttributes)
		Common.saveImages(Path("/home/rrasulov/nntest/attractiveimages.png"), attractiveRandomImages)
		
		maleAttributes = torch.tensor([1., 0., 0., 0., 0.], device=device).repeat(8, 1)
		unattractiveRandomImages = generator(latent, maleAttributes)
		Common.saveImages(Path("/home/rrasulov/nntest/unattractiveimages.png"), unattractiveRandomImages)

		_, attr1 = discriminator(attractiveRandomImages)
		_, attr2 = discriminator(unattractiveRandomImages)

		diff = attractiveRandomImages - unattractiveRandomImages
