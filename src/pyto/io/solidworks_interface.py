import os
import win32com.client #pip install pypiwin32
import numpy as np



class SolidWorksInterface:
    def __init__(self):
        try:
            self.sw = win32com.client.Dispatch("SldWorks.Application")  
            self.part = self.sw.ActiveDoc
        except Exception as e:
            print(f"Error: {str(e)}")

        VARIANT = win32com.client.VARIANT
        VT_BOOL = win32com.client.pythoncom.VT_BYREF | win32com.client.pythoncom.VT_BOOL
        self.isWarning = VARIANT(VT_BOOL, False) 

    def getEdgeCount(self):
        try:
            bodies = self.part.GetBodies2(0,True)
            edgeCount = bodies[0].GetEdgeCount()
            return edgeCount
        except Exception as e:
            print(f"Error: {str(e)}")
            return 0
    
    def getFaceCount(self):
        try:
            bodies = self.part.GetBodies2(0,True)
            faceCount = bodies[0].GetFaceCount()
            return faceCount
        except Exception as e:
            print(f"Error: {str(e)}")
            return 0
        
    def getAllDimensions(self):
        try:
            model = self.sw.ActiveDoc
            swConfig = model.ConfigurationManager.ActiveConfiguration
            parameterCount = swConfig.GetParameterCount
            print(f"Number of parameters: {parameterCount}")
            dimensions = []
            names = []
            values = []
            swConfig.GetParameters(names, values)
            dimensions = list(zip(names, values))
            print(dimensions)
            input("Press Enter to continue...")
            return dimensions
        except Exception as e:
            print(f"Error: {str(e)}")
            input("Press Enter to continue...")
            return []

    def getDimension(self,dimensionName):
        try:
            model = self.sw.ActiveDoc
            myDimension = model.Parameter(dimensionName)
            return myDimension.SystemValue
        except Exception as e:
            return False
        
    
    def checkAllFeatures(self):
        model = self.sw.ActiveDoc
        feat = model.FirstFeature
        while feat is not None:
            code = feat.GetErrorCode2(self.isWarning)
            if (code != 0):
                return False
            feat = feat.GetNextFeature
        return True

    def setDimensions(self,dimensionNames, values):
        try:
            model = self.sw.ActiveDoc
            for i in range(len(dimensionNames)):
                dimensionName = dimensionNames[i]
                value = values[i]
                myDimension = model.Parameter(dimensionName)
                myDimension.SystemValue = value
            success = model.EditRebuild3
            if not success:
                return False
            if not self.isBodyValid():
                return False
            success = self.checkAllFeatures()
            if not success:
                return False

            return True
        except Exception as e:
            return False
        
    def setDimension(self,dimensionName, value):
        try:
            model = self.sw.ActiveDoc
            myDimension = model.Parameter(dimensionName)
            myDimension.SystemValue = value
            success = model.EditRebuild3
            if not success:
                return False
            if not self.isBodyValid():
                return False
            success = self.checkAllFeatures()
            if not success:
                return False
            return True
        except Exception as e:
            return False
        
    def getMassProperties(self):
        try:
            model = self.sw.ActiveDoc
            body = model.GetBodies2(0, True)
            
            massProp = body[0].GetMassProperties(0)
            cg = [x for x in massProp[0:3]]
            volume = massProp[3]
            area = massProp[4]
            inertia = [x for x in massProp[6:12]]
            return [ area, volume, cg, inertia]
        
        except Exception as e:  
            print(f"Error: {str(e)}")
            return False  
        
    def isBodyValid(self):
        try:
            model = self.sw.ActiveDoc
            body = model.GetBodies2(0, True)
            swFaultEnt = body[0].Check3
            count = swFaultEnt.Count
            if count == 0:
                return True
            else:
                return False
        except Exception as e:  
            return False
     
    def saveSTL(self, fileName):
        try:
            self.doc = self.sw.ActiveDoc
            if self.doc is None:
                print("No document is open in SolidWorks")
                return False
            script_dir = os.path.dirname(os.path.abspath(__file__))
            self.stl_file = os.path.join(script_dir, fileName)
            self.doc.SaveAs3(self.stl_file, 0, 2)
            return 
        except Exception as e:
            print(f"Error: {str(e)}")
            return False

    def solveFEAStudy(self):
        try:
            print("Does not work")
            return
            cw = self.sw.GetAddInObject("SldWorks.Simulation")
            sm = cw.COSMOSWORKS.ActiveDoc.StudyManager
            s = sm.GetStudy(0)
            returnCode = s.RunAnalysis
            print(f"Return Code: {returnCode}")
        except Exception as e:
            print(f"Error: {str(e)}")
            return False
        
if __name__ == "__main__":
    from pyto.io.stl_reader import STLGeom

    input("Is SolidWorks open with the part Models/ThreeHolesBracket?\nPress Enter to continue...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sw = SolidWorksInterface()
    fileName = "temp.stl"
    sw.saveSTL(fileName)
    stl_file = os.path.join(script_dir, fileName)
    stl = STLGeom(stl_file)
    stl.plotGeometry()



    dimName = "D1@Sketch2"
    dim0 = sw.getDimension(dimName)  # get dimension
    [area,vol,cg,inertia] = sw.getMassProperties()
    print(f"\nProperties Before:")
    print(f"Dim    : {dim0:.3e}")
    print(f"Area    : {area:.3e}")
    print(f"Volume  : {vol:.3e}")
    print(f"CG      : [{cg[0]:.3e}, {cg[1]:.3e}, {cg[2]:.3e}]")
    print(f"Inertia : [{', '.join([f'{x:.3e}' for x in inertia])}]")
    print(f"Edge Count: {sw.getEdgeCount()}")
    print(f"Face Count: {sw.getFaceCount()}")
    
    if not sw.setDimension(dimName,1.1*dim0):
        print(f"Failed to set dimension. Resetting to original value.")
        sw.setDimension(dimName,dim0)

    dim = sw.getDimension(dimName)  # get dimension
  
    [area,vol,cg,inertia] = sw.getMassProperties()
    print(f"\nProperties After:")
    print(f"Dim    : {dim:.3e}")
    print(f"Area    : {area:.3e}")
    print(f"Volume  : {vol:.3e}")
    print(f"CG      : [{cg[0]:.3e}, {cg[1]:.3e}, {cg[2]:.3e}]")
    print(f"Inertia : [{', '.join([f'{x:.3e}' for x in inertia])}]")
    print(f"Edge Count: {sw.getEdgeCount()}")
    print(f"Face Count: {sw.getFaceCount()}")
    input("Press Enter to continue...")
    sw.setDimension(dimName,dim0)  # reset

    
    
